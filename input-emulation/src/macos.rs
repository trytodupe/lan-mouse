use super::{Emulation, EmulationHandle, error::EmulationError};
use async_trait::async_trait;
use bitflags::bitflags;
use core_foundation::{base::TCFType, string::CFString};
use core_foundation_sys::base::{CFGetTypeID, CFRelease};
use core_foundation_sys::number::{CFNumberGetTypeID, CFNumberGetValue, kCFNumberFloat64Type};
use core_foundation_sys::preferences::{
    CFPreferencesCopyAppValue, CFPreferencesGetAppBooleanValue, kCFPreferencesAnyApplication,
};
use core_foundation_sys::string::CFStringRef;
use core_graphics::base::CGFloat;
use core_graphics::display::{
    CGDirectDisplayID, CGDisplay, CGDisplayBounds, CGGetDisplaysWithRect, CGPoint, CGRect, CGSize,
};
use core_graphics::event::{
    CGEvent, CGEventFlags, CGEventTapLocation, CGEventType, CGKeyCode, CGMouseButton, EventField,
    ScrollEventUnit,
};
use core_graphics::event_source::{CGEventSource, CGEventSourceStateID};
use input_event::{
    BTN_BACK, BTN_FORWARD, BTN_LEFT, BTN_MIDDLE, BTN_RIGHT, Event, KeyboardEvent, PointerEvent,
    scancode,
};
use keycode::{KeyMap, KeyMapping};
use std::cell::{Cell, RefCell};
use std::collections::HashSet;
use std::rc::Rc;
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::{sync::Notify, task::JoinHandle};

use super::error::MacOSEmulationCreationError;

const DEFAULT_REPEAT_DELAY: Duration = Duration::from_millis(500);
const DEFAULT_REPEAT_INTERVAL: Duration = Duration::from_millis(32);
const DOUBLE_CLICK_INTERVAL: Duration = Duration::from_millis(500);
const DISPLAY_WAKE_RETRY_INTERVAL: Duration = Duration::from_secs(1);
const DISPLAY_KEEP_AWAKE_INTERVAL: Duration = Duration::from_secs(30);
const MODIFIER_RECONCILE_SETTLE: Duration = Duration::from_millis(50);
const CURSOR_CACHE_TTL: Duration = Duration::from_millis(150);
const MOTION_COALESCE_INTERVAL: Duration = Duration::from_millis(4);
const MOUSE_SCALING_REFRESH_INTERVAL: Duration = Duration::from_secs(2);
const K_IOPM_USER_ACTIVE_LOCAL: u32 = 0;
const K_CG_EVENT_SOURCE_STATE_COMBINED_SESSION_STATE: i32 = 0;

pub(crate) struct MacOSEmulation {
    /// global event source for all events
    event_source: CGEventSource,
    /// task handle for key repeats
    repeat_task: Option<JoinHandle<()>>,
    /// current state of the mouse buttons (tracked by evdev button code)
    pressed_buttons: HashSet<u32>,
    /// button previously pressed (evdev button code)
    previous_button: Option<u32>,
    /// timestamp of previous click (button down)
    previous_button_click: Option<Instant>,
    /// click state, i.e. number of clicks in quick succession
    button_click_state: i64,
    /// current modifier state
    modifier_state: Rc<Cell<XMods>>,
    /// notify to cancel key repeats
    notify_repeat_task: Arc<Notify>,
    /// cached key for `natural_scroll_enabled`
    natural_scroll_key: CFString,
    /// cached reason string for IOKit display wake assertions
    wake_reason: CFString,
    /// IOKit assertion ID returned by `IOPMAssertionDeclareUserActivity`
    wake_assertion_id: u32,
    /// timestamp of the last `IOPMAssertionDeclareUserActivity` call
    last_user_activity: Option<Instant>,
    /// transient modifiers released by remote input whose WindowServer clearance
    /// has not yet been confirmed (e.g. if lockscreen SecureInput swallowed release)
    pending_verify_clear: XMods,
    /// timestamp of the last modifier release or WindowServer reconciliation attempt
    last_modifier_reconcile: Option<Instant>,
    /// local floating-point cursor accumulator and 4ms motion coalescer to avoid
    /// racing async CGEvent::post against WindowServer reads and flooding EventTaps
    motion: Rc<RefCell<MotionCoalescer>>,
    /// scheduled timer handle for flushing coalesced tail motion
    motion_flush_task: Option<JoinHandle<()>>,
    /// cached macOS `com.apple.mouse.scaling` preference applied to incoming motion
    mouse_scaling: CachedMouseScaling,
}

struct CachedMouseScaling {
    key: CFString,
    value: f64,
    last_refreshed: Option<Instant>,
}

impl CachedMouseScaling {
    fn new() -> Self {
        Self {
            key: CFString::new("com.apple.mouse.scaling"),
            value: 1.0,
            last_refreshed: None,
        }
    }

    fn get(&mut self, now: Instant) -> f64 {
        let stale = self
            .last_refreshed
            .is_none_or(|t| now.saturating_duration_since(t) >= MOUSE_SCALING_REFRESH_INTERVAL);
        if stale {
            self.value = sanitize_mouse_scaling(read_macos_mouse_scaling(&self.key));
            self.last_refreshed = Some(now);
        }
        self.value
    }
}

fn sanitize_mouse_scaling(raw: Option<f64>) -> f64 {
    match raw {
        Some(v) if v.is_finite() && v > 0.0 => v,
        _ => 1.0,
    }
}

fn read_macos_mouse_scaling(key: &CFString) -> Option<f64> {
    unsafe {
        let value = CFPreferencesCopyAppValue(key.as_concrete_TypeRef(), kCFPreferencesAnyApplication);
        if value.is_null() {
            return None;
        }
        let result = if CFGetTypeID(value) == CFNumberGetTypeID() {
            let mut scaling: f64 = 0.0;
            let ok = CFNumberGetValue(
                value.cast(),
                kCFNumberFloat64Type,
                (&mut scaling as *mut f64).cast(),
            );
            ok.then_some(scaling)
        } else {
            None
        };
        CFRelease(value);
        result
    }
}

#[derive(Debug, PartialEq, Eq)]
enum MotionAction {
    FlushNow,
    ScheduleFlush(Duration),
    Coalesced,
}

#[derive(Default)]
struct MotionCoalescer {
    cursor: VirtualCursor,
    last_post: Option<Instant>,
    pending_dx: CGFloat,
    pending_dy: CGFloat,
    pending_event_type: Option<CGEventType>,
    flush_scheduled: bool,
}

impl MotionCoalescer {
    fn invalidate(&mut self) {
        self.cursor.invalidate();
        self.last_post = None;
        self.pending_dx = 0.0;
        self.pending_dy = 0.0;
        self.pending_event_type = None;
        self.flush_scheduled = false;
    }

    fn push_motion(
        &mut self,
        now: Instant,
        dx: CGFloat,
        dy: CGFloat,
        event_type: CGEventType,
    ) -> MotionAction {
        self.pending_dx += dx;
        self.pending_dy += dy;
        self.pending_event_type = Some(event_type);

        let due_in = self
            .last_post
            .map(|t| MOTION_COALESCE_INTERVAL.saturating_sub(now.saturating_duration_since(t)))
            .unwrap_or(Duration::ZERO);
        if due_in.is_zero() {
            MotionAction::FlushNow
        } else if !self.flush_scheduled {
            self.flush_scheduled = true;
            MotionAction::ScheduleFlush(due_in)
        } else {
            MotionAction::Coalesced
        }
    }

    fn take_pending(
        &mut self,
        now: Instant,
        read_system_pos: impl FnOnce() -> Option<CGPoint>,
        clamp: impl FnOnce(CGFloat, CGFloat, CGFloat, CGFloat) -> (CGFloat, CGFloat),
    ) -> Option<(CGEventType, CGPoint, i64, i64)> {
        self.flush_scheduled = false;
        let event_type = self.pending_event_type.take()?;
        let dx = std::mem::take(&mut self.pending_dx);
        let dy = std::mem::take(&mut self.pending_dy);
        let (pos, int_dx, int_dy) = self.cursor.advance(now, dx, dy, read_system_pos, clamp)?;
        self.last_post = Some(now);
        Some((event_type, pos, int_dx, int_dy))
    }

    fn location_for_button(
        &mut self,
        now: Instant,
        read_system_pos: impl FnOnce() -> Option<CGPoint>,
    ) -> Option<CGPoint> {
        self.cursor.location_for_button(now, read_system_pos)
    }
}

fn post_motion_event(
    event_source: &CGEventSource,
    event_type: CGEventType,
    mouse_location: CGPoint,
    int_dx: i64,
    int_dy: i64,
) {
    let event = match CGEvent::new_mouse_event(
        event_source.clone(),
        event_type,
        mouse_location,
        CGMouseButton::Left,
    ) {
        Ok(e) => e,
        Err(_) => {
            log::warn!("mouse event creation failed!");
            return;
        }
    };
    event.set_integer_value_field(EventField::MOUSE_EVENT_DELTA_X, int_dx);
    event.set_integer_value_field(EventField::MOUSE_EVENT_DELTA_Y, int_dy);
    event.post(CGEventTapLocation::HID);
}

fn flush_motion_state(event_source: &CGEventSource, motion: &Rc<RefCell<MotionCoalescer>>) {
    let now = Instant::now();
    let pending = {
        let mut coalescer = motion.borrow_mut();
        let src = event_source.clone();
        coalescer.take_pending(
            now,
            || CGEvent::new(src).ok().map(|e| e.location()),
            clamp_to_screen_space,
        )
    };
    if let Some((event_type, mouse_location, int_dx, int_dy)) = pending {
        post_motion_event(event_source, event_type, mouse_location, int_dx, int_dy);
    }
}

#[derive(Default)]
struct VirtualCursor {
    pos: Option<(CGFloat, CGFloat)>,
    last_updated: Option<Instant>,
    delta_rem_x: CGFloat,
    delta_rem_y: CGFloat,
}

impl VirtualCursor {
    fn invalidate(&mut self) {
        self.pos = None;
        self.last_updated = None;
        self.delta_rem_x = 0.0;
        self.delta_rem_y = 0.0;
    }

    fn resolve(
        &mut self,
        now: Instant,
        read_system_pos: impl FnOnce() -> Option<CGPoint>,
    ) -> Option<(CGFloat, CGFloat)> {
        if let (Some(pos), Some(last)) = (self.pos, self.last_updated) {
            if now.saturating_duration_since(last) < CURSOR_CACHE_TTL {
                return Some(pos);
            }
        }
        let sys = read_system_pos()?;
        let pos = (sys.x, sys.y);
        self.pos = Some(pos);
        self.last_updated = Some(now);
        self.delta_rem_x = 0.0;
        self.delta_rem_y = 0.0;
        Some(pos)
    }

    fn advance(
        &mut self,
        now: Instant,
        dx: CGFloat,
        dy: CGFloat,
        read_system_pos: impl FnOnce() -> Option<CGPoint>,
        clamp: impl FnOnce(CGFloat, CGFloat, CGFloat, CGFloat) -> (CGFloat, CGFloat),
    ) -> Option<(CGPoint, i64, i64)> {
        let (cur_x, cur_y) = self.resolve(now, read_system_pos)?;
        let (new_x, new_y) = clamp(cur_x, cur_y, dx, dy);
        self.pos = Some((new_x, new_y));
        self.last_updated = Some(now);

        let total_dx = self.delta_rem_x + dx;
        let total_dy = self.delta_rem_y + dy;
        let int_dx = total_dx.round() as i64;
        let int_dy = total_dy.round() as i64;
        self.delta_rem_x = total_dx - (int_dx as CGFloat);
        self.delta_rem_y = total_dy - (int_dy as CGFloat);

        Some((CGPoint::new(new_x, new_y), int_dx, int_dy))
    }

    fn location_for_button(
        &mut self,
        now: Instant,
        read_system_pos: impl FnOnce() -> Option<CGPoint>,
    ) -> Option<CGPoint> {
        let (x, y) = self.resolve(now, read_system_pos)?;
        self.last_updated = Some(now);
        Some(CGPoint::new(x, y))
    }
}

/// Maps an evdev button code to the CGEventType used for drag events.
fn drag_event_type(button: u32) -> CGEventType {
    match button {
        BTN_LEFT => CGEventType::LeftMouseDragged,
        BTN_RIGHT => CGEventType::RightMouseDragged,
        // middle, back, forward, and any other button all use OtherMouseDragged
        _ => CGEventType::OtherMouseDragged,
    }
}

/// Whether "Natural Scrolling" (`com.apple.swipescrolldirection`) is on. Real HID devices get
/// this applied before their CGEvent exists; synthetic events bypass it, so we replicate it here
/// to match what a real mouse would do on this Mac. See lan-mouse#481.
fn natural_scroll_enabled(key: &CFString) -> bool {
    let mut key_exists_and_valid = 0;
    let value = unsafe {
        CFPreferencesGetAppBooleanValue(
            key.as_concrete_TypeRef(),
            kCFPreferencesAnyApplication,
            &mut key_exists_and_valid,
        )
    };
    // default to enabled (macOS's factory default) if unset/invalid
    key_exists_and_valid == 0 || value != 0
}

unsafe impl Send for MacOSEmulation {}

impl MacOSEmulation {
    pub(crate) fn new() -> Result<Self, MacOSEmulationCreationError> {
        request_macos_emulation_permissions()?;

        let event_source = CGEventSource::new(CGEventSourceStateID::CombinedSessionState)
            .map_err(|_| MacOSEmulationCreationError::EventSourceCreation)?;
        Ok(Self {
            event_source,
            pressed_buttons: HashSet::new(),
            previous_button: None,
            previous_button_click: None,
            button_click_state: 0,
            repeat_task: None,
            notify_repeat_task: Arc::new(Notify::new()),
            modifier_state: Rc::new(Cell::new(XMods::empty())),
            natural_scroll_key: CFString::new("com.apple.swipescrolldirection"),
            wake_reason: CFString::new("lan-mouse remote input"),
            wake_assertion_id: 0,
            last_user_activity: None,
            pending_verify_clear: XMods::empty(),
            last_modifier_reconcile: None,
            motion: Rc::new(RefCell::new(MotionCoalescer::default())),
            motion_flush_task: None,
            mouse_scaling: CachedMouseScaling::new(),
        })
    }

    fn flush_pending_motion(&mut self) {
        if let Some(task) = self.motion_flush_task.take() {
            task.abort();
        }
        flush_motion_state(&self.event_source, &self.motion);
    }

    fn declare_user_activity(&mut self) {
        let display_asleep = unsafe { CGDisplayIsAsleep(CGMainDisplayID()) != 0 };
        let now = Instant::now();
        if !should_declare_user_activity(display_asleep, self.last_user_activity, now) {
            return;
        }
        let status = unsafe {
            IOPMAssertionDeclareUserActivity(
                self.wake_reason.as_concrete_TypeRef(),
                K_IOPM_USER_ACTIVE_LOCAL,
                &mut self.wake_assertion_id,
            )
        };
        if status == 0 {
            self.last_user_activity = Some(now);
            if display_asleep {
                log::info!(
                    "woke sleeping macOS display via IOPMAssertionDeclareUserActivity (id={})",
                    self.wake_assertion_id
                );
            }
        } else {
            log::warn!("IOPMAssertionDeclareUserActivity failed with status {status}");
        }
    }

    fn clear_stuck_system_modifiers(&self, extra_flags: CGEventFlags) {
        let system_flags = CGEventFlags::from_bits_retain(unsafe {
            CGEventSourceFlagsState(K_CG_EVENT_SOURCE_STATE_COMBINED_SESSION_STATE)
        });
        let stuck_keycodes = transient_modifier_keycodes(system_flags | extra_flags);
        if !stuck_keycodes.is_empty() {
            log::debug!(
                "clearing stuck macOS modifiers: system={system_flags:?} extra={extra_flags:?} keycodes={stuck_keycodes:?}"
            );
            for keycode in stuck_keycodes {
                modifier_key_event(self.event_source.clone(), keycode, XMods::empty());
            }
        }
    }

    fn note_modifiers_released(&mut self, released: XMods) {
        let released = released & !XMods::LockMask;
        if !released.is_empty() {
            self.pending_verify_clear |= released;
            self.last_modifier_reconcile = Some(Instant::now());
        }
    }

    fn reconcile_released_modifiers(&mut self) {
        if self.pending_verify_clear.is_empty() {
            return;
        }
        let now = Instant::now();
        if self
            .last_modifier_reconcile
            .is_some_and(|t| now.saturating_duration_since(t) < MODIFIER_RECONCILE_SETTLE)
        {
            return;
        }
        let system_flags = CGEventFlags::from_bits_retain(unsafe {
            CGEventSourceFlagsState(K_CG_EVENT_SOURCE_STATE_COMBINED_SESSION_STATE)
        });
        let active = self.modifier_state.get();
        let (still_pending, keycodes) =
            plan_modifier_reconcile(self.pending_verify_clear, active, system_flags);
        self.pending_verify_clear = still_pending;
        if !keycodes.is_empty() {
            log::debug!(
                "re-clearing macOS modifiers still latched in WindowServer: system={system_flags:?} active={active:?} keycodes={keycodes:?}"
            );
            for keycode in keycodes {
                modifier_key_event(self.event_source.clone(), keycode, active);
            }
            self.last_modifier_reconcile = Some(now);
        }
    }

    async fn spawn_repeat_task(&mut self, key: u16) {
        // there can only be one repeating key and it's
        // always the last to be pressed
        self.cancel_repeat_task().await;
        // initial key event
        key_event(self.event_source.clone(), key, 1, self.modifier_state.get());
        // repeat task
        let event_source = self.event_source.clone();
        let notify = self.notify_repeat_task.clone();
        let modifiers = self.modifier_state.clone();
        let repeat_task = tokio::task::spawn_local(async move {
            let stop = tokio::select! {
                _ = tokio::time::sleep(DEFAULT_REPEAT_DELAY) => false,
                _ = notify.notified() => true,
            };
            if !stop {
                loop {
                    key_event(event_source.clone(), key, 1, modifiers.get());
                    tokio::select! {
                        _ = tokio::time::sleep(DEFAULT_REPEAT_INTERVAL) => {},
                        _ = notify.notified() => break,
                    }
                }
            }
            // Always release the key with the correct CGKeyCode, regardless of
            // whether the repeat loop ran. This matches @feschber's review
            // request: "still release the key repeat task but with the correct
            // code."
            //
            // Do NOT call update_modifiers here: `key` is a Mac CGKeyCode but
            // update_modifiers expects a Linux evdev scancode, and the two
            // codespaces collide (e.g. Mac LeftShift=56 == Linux KeyLeftAlt=56,
            // Mac Down=125 == Linux KeyLeftMeta=125), corrupting modifier
            // state for chords like Shift+Option+X or Cmd+Down. Modifier state
            // is owned by the main consume() loop, which already calls
            // update_modifiers with the correct Linux scancode on the real key
            // release event from the client.
            key_event(event_source.clone(), key, 0, modifiers.get());
        });
        self.repeat_task = Some(repeat_task);
    }

    async fn cancel_repeat_task(&mut self) {
        if let Some(task) = self.repeat_task.take() {
            self.notify_repeat_task.notify_waiters();
            let _ = task.await;
        }
    }
}

fn request_macos_emulation_permissions() -> Result<(), MacOSEmulationCreationError> {
    // Request both permissions up front so the user sees both TCC prompts
    // on the first launch. See the matching comment in input-capture/src/
    // macos.rs::request_macos_capture_permissions for the rationale.
    let accessibility = request_accessibility_permission();
    let input_control = request_input_control_permission();

    if !accessibility {
        return Err(MacOSEmulationCreationError::AccessibilityPermission);
    }
    if !input_control {
        return Err(MacOSEmulationCreationError::InputControlPermission);
    }
    Ok(())
}

fn request_accessibility_permission() -> bool {
    // Silent check. The GUI owns the one-time user-visible prompt at
    // startup (see lan_mouse_gtk::macos_privacy).
    unsafe { AXIsProcessTrusted() }
}

fn request_input_control_permission() -> bool {
    unsafe { CGPreflightPostEventAccess() }
}

#[link(name = "CoreGraphics", kind = "framework")]
extern "C" {
    fn CGPreflightPostEventAccess() -> bool;
    fn CGMainDisplayID() -> CGDirectDisplayID;
    fn CGDisplayIsAsleep(display: CGDirectDisplayID) -> u32;
    fn CGEventSourceFlagsState(state_id: i32) -> u64;
}

#[link(name = "IOKit", kind = "framework")]
extern "C" {
    fn IOPMAssertionDeclareUserActivity(
        assertion_name: CFStringRef,
        user_type: u32,
        assertion_id: *mut u32,
    ) -> i32;
}

#[link(name = "ApplicationServices", kind = "framework")]
extern "C" {
    fn AXIsProcessTrusted() -> bool;
}

/// Mac virtual key codes for transient modifiers (HIToolbox/Events.h).
const MAC_KEY_LEFT_COMMAND: u16 = 0x37;
const MAC_KEY_LEFT_SHIFT: u16 = 0x38;
const MAC_KEY_LEFT_OPTION: u16 = 0x3A;
const MAC_KEY_LEFT_CONTROL: u16 = 0x3B;

/// Mac virtual key codes for the four arrow keys.
const MAC_KEY_LEFT: u16 = 0x7B;
const MAC_KEY_RIGHT: u16 = 0x7C;
const MAC_KEY_DOWN: u16 = 0x7D;
const MAC_KEY_UP: u16 = 0x7E;

fn should_declare_user_activity(
    display_asleep: bool,
    last_activity: Option<Instant>,
    now: Instant,
) -> bool {
    match last_activity {
        None => true,
        Some(last) => {
            let elapsed = now.saturating_duration_since(last);
            if display_asleep {
                elapsed >= DISPLAY_WAKE_RETRY_INTERVAL
            } else {
                elapsed >= DISPLAY_KEEP_AWAKE_INTERVAL
            }
        }
    }
}

fn is_user_activity_event(event: &Event) -> bool {
    match event {
        Event::Pointer(_) => true,
        Event::Keyboard(KeyboardEvent::Key { state, .. }) => *state != 0,
        Event::Keyboard(KeyboardEvent::Modifiers { depressed, .. }) => *depressed != 0,
    }
}

/// Returns the macOS virtual keycodes for any non-locking modifiers set in `flags`.
/// Caps Lock (`CGEventFlagAlphaShift`) is intentionally excluded so lock state is preserved.
fn transient_modifier_keycodes(flags: CGEventFlags) -> Vec<u16> {
    let mut keycodes = Vec::new();
    if flags.contains(CGEventFlags::CGEventFlagShift) {
        keycodes.push(MAC_KEY_LEFT_SHIFT);
    }
    if flags.contains(CGEventFlags::CGEventFlagControl) {
        keycodes.push(MAC_KEY_LEFT_CONTROL);
    }
    if flags.contains(CGEventFlags::CGEventFlagAlternate) {
        keycodes.push(MAC_KEY_LEFT_OPTION);
    }
    if flags.contains(CGEventFlags::CGEventFlagCommand) {
        keycodes.push(MAC_KEY_LEFT_COMMAND);
    }
    keycodes
}

/// Computes which previously released remote modifiers are still latched in
/// WindowServer (`system_flags`) and need clearing `FlagsChanged` events.
fn plan_modifier_reconcile(
    pending: XMods,
    active: XMods,
    system_flags: CGEventFlags,
) -> (XMods, Vec<u16>) {
    let check = (pending & !XMods::LockMask).difference(active);
    let stuck_flags = system_flags & to_cgevent_flags(check);
    let keycodes = transient_modifier_keycodes(stuck_flags);
    let mut still_pending = XMods::empty();
    if stuck_flags.contains(CGEventFlags::CGEventFlagShift) {
        still_pending |= XMods::ShiftMask;
    }
    if stuck_flags.contains(CGEventFlags::CGEventFlagControl) {
        still_pending |= XMods::ControlMask;
    }
    if stuck_flags.contains(CGEventFlags::CGEventFlagAlternate) {
        still_pending |= XMods::Mod1Mask;
    }
    if stuck_flags.contains(CGEventFlags::CGEventFlagCommand) {
        still_pending |= XMods::Mod4Mask;
    }
    (still_pending, keycodes)
}

fn is_arrow_key(key: u16) -> bool {
    matches!(
        key,
        MAC_KEY_LEFT | MAC_KEY_RIGHT | MAC_KEY_DOWN | MAC_KEY_UP
    )
}

fn key_event(event_source: CGEventSource, key: u16, state: u8, modifiers: XMods) {
    let event = match CGEvent::new_keyboard_event(event_source, key, state != 0) {
        Ok(e) => e,
        Err(_) => {
            log::warn!("unable to create key event");
            return;
        }
    };
    let mut flags = to_cgevent_flags(modifiers);
    // Hardware-generated arrow keys on macOS carry NumericPad + SecondaryFn.
    // CGEventTap-based hotkey matchers (e.g. tiling window managers) check
    // these flags to recognize navigation keys; without them synthesized
    // arrow chords fall through to the focused app.
    if is_arrow_key(key) {
        flags |= CGEventFlags::CGEventFlagNumericPad | CGEventFlags::CGEventFlagSecondaryFn;
    }
    event.set_flags(flags);
    event.post(CGEventTapLocation::HID);
    log::trace!("key event: {key} {state}");
}

/// Posts a `FlagsChanged` event for a modifier key.
///
/// The event MUST carry the modifier's real virtual keycode. A bare
/// `CGEvent::new()` defaults to keycode 0 (`kVK_ANSI_A`), so every modifier
/// change arrived in apps as a phantom "A" key event — holding Ctrl registered
/// as Ctrl+A and shortcut recorders captured "A" (issue #450).
///
/// Carrying the real keycode also matters for consumers that track *physical*
/// modifier transitions through AppKit's `flagsChanged(with:)` rather than the
/// flags on the key-down event — notably Apple Virtualization.framework guest
/// views (`VZVirtualMachineView`), which derive guest modifier state from these
/// `FlagsChanged` events. The event is built as a key-down so it gets a valid
/// keycode; the type is then overridden to `FlagsChanged` and the *current*
/// modifier flags (already updated by the caller) describe the new state.
fn modifier_key_event(event_source: CGEventSource, key: u16, depressed: XMods) {
    let Ok(event) = CGEvent::new_keyboard_event(event_source, key, true) else {
        log::warn!("could not create modifier key event");
        return;
    };
    event.set_type(CGEventType::FlagsChanged);
    event.set_flags(modifier_flags_changed_flags(depressed));
    event.post(CGEventTapLocation::HID);
    log::trace!("modifier key event: {key} {depressed:?}");
}

/// Builds the flag set for a modifier `FlagsChanged` event.
///
/// Combines the device-INDEPENDENT modifier word (what ordinary AppKit apps
/// read) with the device-DEPENDENT low-word bits (IOKit `NX_DEVICE*KEYMASK` from
/// `IOKit/hidsystem/IOLLEvent.h`) that a real hardware keyboard sets.
///
/// This matters for Apple Virtualization.framework guest views
/// (`VZVirtualMachineView`, used by UTM's Apple backend, Parallels' macOS
/// guests, VirtualBuddy, etc.): they derive the guest's modifier state from the
/// `flagsChanged(with:)` responder method and read the device-dependent low
/// word, not the per-key flags. macOS does NOT synthesize the low-word bits for
/// posted (synthetic) events, so until we set them ourselves Cmd/Ctrl/Shift/Opt
/// chords reached the guest unmodified (Shift+2 → "2", Cmd+C did nothing).
///
/// Ordinary apps mask incoming events to the device-independent word
/// (`deviceIndependentFlagsMask`) and ignore these bits, so emitting them is
/// hardware-faithful and safe for every app — no VM/bundle-id detection is
/// required. See issue #450 and https://developer.apple.com/forums/thread/766014
fn modifier_flags_changed_flags(depressed: XMods) -> CGEventFlags {
    // Device-dependent left/right modifier bits (IOLLEvent.h). lan-mouse collapses
    // left and right modifiers into a single mask, so we emit the left-hand device
    // bit; AltGr (Mod5 / ISO_Level3_Shift) is physically the right Alt, so it maps
    // to the right Option bit.
    const NX_DEVICE_L_CTRL: u64 = 0x0000_0001;
    const NX_DEVICE_L_SHIFT: u64 = 0x0000_0002;
    const NX_DEVICE_L_CMD: u64 = 0x0000_0008;
    const NX_DEVICE_L_ALT: u64 = 0x0000_0020;
    const NX_DEVICE_R_ALT: u64 = 0x0000_0040;

    let mut device_bits: u64 = 0;
    if depressed.contains(XMods::ShiftMask) {
        device_bits |= NX_DEVICE_L_SHIFT;
    }
    if depressed.contains(XMods::ControlMask) {
        device_bits |= NX_DEVICE_L_CTRL;
    }
    if depressed.contains(XMods::Mod1Mask) {
        device_bits |= NX_DEVICE_L_ALT;
    }
    if depressed.contains(XMods::Mod5Mask) {
        device_bits |= NX_DEVICE_R_ALT;
    }
    if depressed.contains(XMods::Mod4Mask) {
        device_bits |= NX_DEVICE_L_CMD;
    }

    // CGEventFlagNonCoalesced is bit 8 (0x100), the marker a real hardware
    // FlagsChanged carries on both press and release; VZ expects it present.
    let flags = to_cgevent_flags(depressed) | CGEventFlags::CGEventFlagNonCoalesced;
    CGEventFlags::from_bits_retain(flags.bits() | device_bits)
}

fn get_display_at_point(x: CGFloat, y: CGFloat) -> Option<CGDirectDisplayID> {
    let mut displays: [CGDirectDisplayID; 16] = [0; 16];
    let mut display_count: u32 = 0;
    let rect = CGRect::new(&CGPoint::new(x, y), &CGSize::new(0.0, 0.0));

    let error = unsafe {
        CGGetDisplaysWithRect(
            rect,
            1,
            displays.as_mut_ptr(),
            &mut display_count as *mut u32,
        )
    };

    if error != 0 {
        log::warn!("error getting displays at point ({x}, {y}): {error}");
        return Option::None;
    }

    if display_count == 0 {
        log::debug!("no displays found at point ({x}, {y})");
        return Option::None;
    }

    displays.first().copied()
}

fn get_display_bounds(display: CGDirectDisplayID) -> (CGFloat, CGFloat, CGFloat, CGFloat) {
    unsafe {
        let bounds = CGDisplayBounds(display);
        let min_x = bounds.origin.x;
        let max_x = bounds.origin.x + bounds.size.width;
        let min_y = bounds.origin.y;
        let max_y = bounds.origin.y + bounds.size.height;
        (min_x as f64, min_y as f64, max_x as f64, max_y as f64)
    }
}

/// Returns the active display closest to the given point.
/// Used when the cursor is not on any display, which can happen
/// after the display configuration changed (e.g. a display was removed).
fn get_nearest_display(x: CGFloat, y: CGFloat) -> Option<CGDirectDisplayID> {
    let displays = match CGDisplay::active_displays() {
        Ok(displays) => displays,
        Err(error) => {
            log::warn!("error getting active displays: {error}");
            return None;
        }
    };
    nearest_display(
        x,
        y,
        displays
            .into_iter()
            .map(|display| (display, get_display_bounds(display))),
    )
}

/// Returns the display whose bounds `(min_x, min_y, max_x, max_y)` are closest
/// to the given point. `max_x` / `max_y` are exclusive.
fn nearest_display(
    x: CGFloat,
    y: CGFloat,
    displays: impl IntoIterator<Item = (CGDirectDisplayID, (CGFloat, CGFloat, CGFloat, CGFloat))>,
) -> Option<CGDirectDisplayID> {
    let distance_sq = |(min_x, min_y, max_x, max_y): (CGFloat, CGFloat, CGFloat, CGFloat)| {
        let dx: CGFloat = (min_x - x).max(x - (max_x - 1.)).max(0.);
        let dy: CGFloat = (min_y - y).max(y - (max_y - 1.)).max(0.);
        dx * dx + dy * dy
    };
    displays
        .into_iter()
        .min_by(|(_, a), (_, b)| distance_sq(*a).total_cmp(&distance_sq(*b)))
        .map(|(display, _)| display)
}

fn clamp_to_screen_space(
    current_x: CGFloat,
    current_y: CGFloat,
    dx: CGFloat,
    dy: CGFloat,
) -> (CGFloat, CGFloat) {
    // Check which display the mouse is currently on
    // Determine what the location of the mouse would be after applying the move
    // Get the display at the new location
    // If the point is not on a display
    //   Clamp the mouse to the current display
    // Else If the point is on a display
    //   Clamp the mouse to the new display
    let current_display = match get_display_at_point(current_x, current_y)
        .or_else(|| get_nearest_display(current_x, current_y))
    {
        Some(display) => display,
        None => {
            log::warn!("could not get current display!");
            return (current_x, current_y);
        }
    };

    let new_x = current_x + dx;
    let new_y = current_y + dy;

    let final_display = get_display_at_point(new_x, new_y).unwrap_or(current_display);
    let (min_x, min_y, max_x, max_y) = get_display_bounds(final_display);

    (
        new_x.clamp(min_x, max_x - 1.),
        new_y.clamp(min_y, max_y - 1.),
    )
}

#[async_trait]
impl Emulation for MacOSEmulation {
    async fn consume(
        &mut self,
        event: Event,
        _handle: EmulationHandle,
    ) -> Result<(), EmulationError> {
        log::trace!("{event:?}");
        if is_user_activity_event(&event) {
            self.declare_user_activity();
            self.reconcile_released_modifiers();
        }
        match event {
            Event::Pointer(pointer_event) => {
                match pointer_event {
                    PointerEvent::Motion { time: _, dx, dy } => {
                        // If any button is held, emit a drag event for it;
                        // otherwise emit a normal mouse-moved event.
                        let event_type = self
                            .pressed_buttons
                            .iter()
                            .next()
                            .map(|&btn| drag_event_type(btn))
                            .unwrap_or(CGEventType::MouseMoved);

                        let now = Instant::now();
                        let scale = self.mouse_scaling.get(now);
                        let action = self.motion.borrow_mut().push_motion(
                            now,
                            dx * scale,
                            dy * scale,
                            event_type,
                        );
                        match action {
                            MotionAction::FlushNow => {
                                self.flush_pending_motion();
                            }
                            MotionAction::ScheduleFlush(delay) => {
                                let event_source = self.event_source.clone();
                                let motion = self.motion.clone();
                                self.motion_flush_task = Some(tokio::task::spawn_local(async move {
                                    tokio::time::sleep(delay).await;
                                    flush_motion_state(&event_source, &motion);
                                }));
                            }
                            MotionAction::Coalesced => {}
                        }
                    }
                    PointerEvent::Button {
                        time: _,
                        button,
                        state,
                    } => {
                        self.flush_pending_motion();
                        // button number for OtherMouse events (3 = back, 4 = forward, etc.)
                        let cg_button_number: Option<i64> = match button {
                            BTN_BACK => Some(3),
                            BTN_FORWARD => Some(4),
                            _ => None,
                        };
                        let (event_type, mouse_button) = match (button, state) {
                            (BTN_LEFT, 1) => (CGEventType::LeftMouseDown, CGMouseButton::Left),
                            (BTN_LEFT, 0) => (CGEventType::LeftMouseUp, CGMouseButton::Left),
                            (BTN_RIGHT, 1) => (CGEventType::RightMouseDown, CGMouseButton::Right),
                            (BTN_RIGHT, 0) => (CGEventType::RightMouseUp, CGMouseButton::Right),
                            (BTN_MIDDLE, 1) => (CGEventType::OtherMouseDown, CGMouseButton::Center),
                            (BTN_MIDDLE, 0) => (CGEventType::OtherMouseUp, CGMouseButton::Center),
                            (BTN_BACK, 1) | (BTN_FORWARD, 1) => {
                                (CGEventType::OtherMouseDown, CGMouseButton::Center)
                            }
                            (BTN_BACK, 0) | (BTN_FORWARD, 0) => {
                                (CGEventType::OtherMouseUp, CGMouseButton::Center)
                            }
                            _ => {
                                log::warn!("invalid button event: {button},{state}");
                                return Ok(());
                            }
                        };
                        // store button state using the evdev button code so
                        // back, forward, and middle are tracked independently
                        if state == 1 {
                            self.pressed_buttons.insert(button);
                        } else {
                            self.pressed_buttons.remove(&button);
                        }

                        // update double-click tracking using the evdev button
                        // code so that back/forward don't alias with middle
                        if state == 1 {
                            if self.previous_button == Some(button)
                                && self
                                    .previous_button_click
                                    .is_some_and(|i| i.elapsed() < DOUBLE_CLICK_INTERVAL)
                            {
                                self.button_click_state += 1;
                            } else {
                                self.button_click_state = 1;
                            }
                            self.previous_button = Some(button);
                            self.previous_button_click = Some(Instant::now());
                        }

                        log::debug!("click_state: {}", self.button_click_state);
                        let now = Instant::now();
                        let event_source = self.event_source.clone();
                        let location = match self.motion.borrow_mut().location_for_button(now, || {
                            CGEvent::new(event_source).ok().map(|e| e.location())
                        }) {
                            Some(l) => l,
                            None => {
                                log::warn!("could not get mouse location!");
                                return Ok(());
                            }
                        };
                        let event = match CGEvent::new_mouse_event(
                            self.event_source.clone(),
                            event_type,
                            location,
                            mouse_button,
                        ) {
                            Ok(e) => e,
                            Err(()) => {
                                log::warn!("mouse event creation failed!");
                                return Ok(());
                            }
                        };
                        event.set_integer_value_field(
                            EventField::MOUSE_EVENT_CLICK_STATE,
                            self.button_click_state,
                        );
                        // Set the button number for extra buttons (back=3, forward=4)
                        if let Some(btn_num) = cg_button_number {
                            event.set_integer_value_field(
                                EventField::MOUSE_EVENT_BUTTON_NUMBER,
                                btn_num,
                            );
                        }
                        // Strip any stale modifier bits that were released remotely
                        // (e.g. during lockscreen SecureInput) so a left-click cannot
                        // inherit a latched Ctrl flag and turn into a right-click.
                        if !self.pending_verify_clear.is_empty() {
                            let stale = to_cgevent_flags(
                                self.pending_verify_clear
                                    .difference(self.modifier_state.get()),
                            );
                            event.set_flags(event.get_flags().difference(stale));
                        }
                        event.post(CGEventTapLocation::HID);
                    }
                    PointerEvent::Axis {
                        time: _,
                        axis,
                        value,
                    } => {
                        self.flush_pending_motion();
                        let value = if natural_scroll_enabled(&self.natural_scroll_key) {
                            -value as i32
                        } else {
                            value as i32
                        };
                        let (count, wheel1, wheel2, wheel3) = match axis {
                            0 => (1, value, 0, 0), // 0 = vertical => 1 scroll wheel device (y axis)
                            1 => (2, 0, value, 0), // 1 = horizontal => 2 scroll wheel devices (y, x) -> (0, x)
                            _ => {
                                log::warn!("invalid scroll event: {axis}, {value}");
                                return Ok(());
                            }
                        };
                        let event = match CGEvent::new_scroll_event(
                            self.event_source.clone(),
                            ScrollEventUnit::PIXEL,
                            count,
                            wheel1,
                            wheel2,
                            wheel3,
                        ) {
                            Ok(e) => e,
                            Err(()) => {
                                log::warn!("scroll event creation failed!");
                                return Ok(());
                            }
                        };
                        event.post(CGEventTapLocation::HID);
                    }
                    PointerEvent::AxisDiscrete120 { axis, value } => {
                        self.flush_pending_motion();
                        let value = if natural_scroll_enabled(&self.natural_scroll_key) {
                            value
                        } else {
                            -value
                        };
                        const LINES_PER_STEP: i32 = 3;
                        let (count, wheel1, wheel2, wheel3) = match axis {
                            0 => (1, value / (120 / LINES_PER_STEP), 0, 0), // 0 = vertical => 1 scroll wheel device (y axis)
                            1 => (2, 0, value / (120 / LINES_PER_STEP), 0), // 1 = horizontal => 2 scroll wheel devices (y, x) -> (0, x)
                            _ => {
                                log::warn!("invalid scroll event: {axis}, {value}");
                                return Ok(());
                            }
                        };
                        let event = match CGEvent::new_scroll_event(
                            self.event_source.clone(),
                            ScrollEventUnit::LINE,
                            count,
                            wheel1,
                            wheel2,
                            wheel3,
                        ) {
                            Ok(e) => e,
                            Err(()) => {
                                log::warn!("scroll event creation failed!");
                                return Ok(());
                            }
                        };
                        event.post(CGEventTapLocation::HID);
                    }
                }

                // reset button click state in case it's not a button event
                if !matches!(pointer_event, PointerEvent::Button { .. }) {
                    self.button_click_state = 0;
                }
            }
            Event::Keyboard(keyboard_event) => match keyboard_event {
                KeyboardEvent::Key {
                    time: _,
                    key,
                    state,
                } => {
                    // Fallback table for Linux evdev keys that have no macOS CGKeyCode in
                    // the keycode crate's Chromium-derived table. F13/F14/F15 are the
                    // conventional macOS stand-ins for Print Screen / Scroll Lock / Pause,
                    // which do not exist on Apple keyboards.
                    let code: CGKeyCode = match scancode::Linux::try_from(key) {
                        Ok(scancode::Linux::KeySysrq) => 0x69,      // F13
                        Ok(scancode::Linux::KeyScrollLock) => 0x6B, // F14
                        Ok(scancode::Linux::KeyPause) => 0x71,      // F15
                        _ => match KeyMap::from_key_mapping(KeyMapping::Evdev(key as u16)) {
                            Ok(k) => k.mac as CGKeyCode,
                            Err(_) => {
                                log::warn!("unable to map key event");
                                return Ok(());
                            }
                        },
                    };
                    let is_caps_lock = matches!(
                        scancode::Linux::try_from(key),
                        Ok(scancode::Linux::KeyCapsLock)
                    );
                    let prev_mods = self.modifier_state.get();
                    let is_modifier = update_modifiers(&self.modifier_state, key, state);
                    if is_modifier {
                        let next_mods = self.modifier_state.get();
                        self.pending_verify_clear.remove(next_mods);
                        self.note_modifiers_released(prev_mods.difference(next_mods));
                        // Modifier keys are posted as FlagsChanged events carrying
                        // their real keycode (see modifier_key_event). They must NOT
                        // enter the key-repeat machinery: there is only one repeat
                        // slot, so pressing a second modifier would cancel the first
                        // modifier's repeat task and post a keyUp while it is still
                        // physically held, tearing chords apart (issue #450, #357).
                        //
                        // macOS hardware keyboards emit FlagsChanged for Caps Lock
                        // only on key-down when AlphaShift toggles, never on release.
                        if !is_caps_lock || state == 1 {
                            modifier_key_event(
                                self.event_source.clone(),
                                code,
                                next_mods,
                            );
                        }
                    } else {
                        match state {
                            // pressed
                            1 => self.spawn_repeat_task(code).await,
                            _ => self.cancel_repeat_task().await,
                        }
                    }
                }
                KeyboardEvent::Modifiers {
                    depressed,
                    latched,
                    locked,
                    group,
                } => {
                    // Update internal modifier state. During normal typing, each
                    // modifier release arrives as a Key(state=0) event before this
                    // summary update, so `cleared` is empty and no duplicate
                    // FlagsChanged is emitted. If a modifier Key-up was dropped or
                    // skipped (e.g. during release_bind or wake), emit clearing
                    // FlagsChanged events so macOS does not leave modifiers stuck.
                    let prev = self.modifier_state.get();
                    set_modifiers(&self.modifier_state, depressed, latched, locked, group);
                    let next = self.modifier_state.get();
                    let cleared = prev.difference(next);
                    self.pending_verify_clear.remove(next);
                    self.note_modifiers_released(cleared);
                    for keycode in transient_modifier_keycodes(to_cgevent_flags(cleared)) {
                        modifier_key_event(self.event_source.clone(), keycode, next);
                    }
                }
            },
        }
        // FIXME
        Ok(())
    }

    async fn create(&mut self, _handle: EmulationHandle) {
        self.flush_pending_motion();
        self.motion.borrow_mut().invalidate();
    }

    async fn destroy(&mut self, _handle: EmulationHandle) {
        self.flush_pending_motion();
        self.motion.borrow_mut().invalidate();
        self.cancel_repeat_task().await;
        self.pressed_buttons.clear();
        let prev = self.modifier_state.replace(XMods::empty());
        let prev_flags = to_cgevent_flags(prev);
        self.clear_stuck_system_modifiers(prev_flags);
        self.note_modifiers_released(prev);
    }

    async fn terminate(&mut self) {}
}

fn update_modifiers(modifiers: &Cell<XMods>, key: u32, state: u8) -> bool {
    if let Ok(key) = scancode::Linux::try_from(key) {
        // Caps Lock is a LOCKING modifier: a press toggles a persistent state
        // rather than being active only while physically held. Toggle on
        // key-down and ignore key-up, so the AlphaShift flag stays set on every
        // following keystroke until Caps Lock is pressed again. (A synthetic
        // CGEvent can't flip the hardware Caps Lock LED, but carrying the flag
        // produces the correct upper-case output — and, like real Caps Lock,
        // leaves the number-row symbols unshifted.)
        if matches!(key, scancode::Linux::KeyCapsLock) {
            if state == 1 {
                let mut mods = modifiers.get();
                mods.toggle(XMods::LockMask);
                modifiers.set(mods);
            }
            return true;
        }
        let mask = match key {
            scancode::Linux::KeyLeftShift | scancode::Linux::KeyRightShift => XMods::ShiftMask,
            scancode::Linux::KeyLeftCtrl | scancode::Linux::KeyRightCtrl => XMods::ControlMask,
            scancode::Linux::KeyLeftAlt | scancode::Linux::KeyRightalt => XMods::Mod1Mask,
            scancode::Linux::KeyLeftMeta | scancode::Linux::KeyRightmeta => XMods::Mod4Mask,
            _ => XMods::empty(),
        };
        // unchanged
        if mask.is_empty() {
            return false;
        }
        let mut mods = modifiers.get();
        match state {
            1 => mods.insert(mask),
            _ => mods.remove(mask),
        }
        modifiers.set(mods);
        true
    } else {
        false
    }
}

fn set_modifiers(
    active_modifiers: &Cell<XMods>,
    depressed: u32,
    latched: u32,
    locked: u32,
    group: u32,
) {
    // XKB sets LockMask in `depressed` while Caps Lock is physically held down,
    // including on the second press that unlocks it (`depressed=LockMask, locked=0`).
    // Strip LockMask from `depressed` so only `locked` controls Caps Lock state.
    let depressed = XMods::from_bits_truncate(depressed) & !XMods::LockMask;
    let _latched = XMods::from_bits_truncate(latched);
    let locked = XMods::from_bits_truncate(locked) & XMods::LockMask;
    let _group = XMods::from_bits_truncate(group);

    active_modifiers.replace(depressed | locked);
}

fn to_cgevent_flags(depressed: XMods) -> CGEventFlags {
    let mut flags = CGEventFlags::empty();
    if depressed.contains(XMods::ShiftMask) {
        flags |= CGEventFlags::CGEventFlagShift;
    }
    if depressed.contains(XMods::LockMask) {
        flags |= CGEventFlags::CGEventFlagAlphaShift;
    }
    if depressed.contains(XMods::ControlMask) {
        flags |= CGEventFlags::CGEventFlagControl;
    }
    // Mod1 is Alt. Mod5 is ISO_Level3_Shift (AltGr), which is how the Alt key is
    // reported on many xkb keymaps (including COSMIC's default) in the wholesale
    // Modifiers state events. Map both to Option so Alt/Option chords are not
    // silently dropped (issue #450).
    if depressed.contains(XMods::Mod1Mask) || depressed.contains(XMods::Mod5Mask) {
        flags |= CGEventFlags::CGEventFlagAlternate;
    }
    if depressed.contains(XMods::Mod4Mask) {
        flags |= CGEventFlags::CGEventFlagCommand;
    }
    flags
}

// From X11/X.h
bitflags! {
    #[repr(C)]
    #[derive(Clone, Copy, Debug, Default, Eq, Hash, Ord, PartialEq, PartialOrd)]
    struct XMods: u32 {
        const ShiftMask = (1<<0);
        const LockMask = (1<<1);
        const ControlMask = (1<<2);
        const Mod1Mask = (1<<3);
        const Mod2Mask = (1<<4);
        const Mod3Mask = (1<<5);
        const Mod4Mask = (1<<6);
        const Mod5Mask = (1<<7);
    }
}

#[cfg(test)]
mod tests {
    use super::{
        CURSOR_CACHE_TTL, DISPLAY_KEEP_AWAKE_INTERVAL, DISPLAY_WAKE_RETRY_INTERVAL,
        MAC_KEY_LEFT_COMMAND, MAC_KEY_LEFT_CONTROL, MAC_KEY_LEFT_OPTION, MAC_KEY_LEFT_SHIFT,
        MOTION_COALESCE_INTERVAL, MotionAction, MotionCoalescer, VirtualCursor, XMods,
        is_user_activity_event, nearest_display, plan_modifier_reconcile, set_modifiers,
        should_declare_user_activity, transient_modifier_keycodes, update_modifiers,
    };
    use core_graphics::display::CGPoint;
    use core_graphics::event::{CGEventFlags, CGEventType};
    use input_event::{Event, KeyboardEvent, PointerEvent, scancode};
    use std::cell::Cell;
    use std::time::{Duration, Instant};

    const LEFT: (u32, (f64, f64, f64, f64)) = (1, (0., 0., 1920., 1080.));
    const RIGHT: (u32, (f64, f64, f64, f64)) = (2, (1920., 0., 3840., 1080.));

    #[test]
    fn nearest_display_no_displays() {
        assert_eq!(nearest_display(0., 0., []), None);
    }

    #[test]
    fn nearest_display_point_on_display() {
        assert_eq!(nearest_display(100., 100., [LEFT, RIGHT]), Some(1));
        assert_eq!(nearest_display(2000., 100., [LEFT, RIGHT]), Some(2));
    }

    #[test]
    fn nearest_display_max_edge_is_exclusive() {
        assert_eq!(nearest_display(1919., 500., [LEFT, RIGHT]), Some(1));
        assert_eq!(nearest_display(1920., 500., [LEFT, RIGHT]), Some(2));
    }

    #[test]
    fn nearest_display_cursor_on_removed_display() {
        // cursor was on the right display, which has been disconnected
        assert_eq!(nearest_display(3000., 500., [LEFT]), Some(1));
        // a display remains on the other side, further away
        let far_left = (3, (-1440., 0., 0., 900.));
        assert_eq!(nearest_display(3000., 500., [far_left, LEFT]), Some(1));
    }

    #[test]
    fn nearest_display_point_off_corner() {
        let below_right = (3, (1920., 1080., 3840., 2160.));
        assert_eq!(nearest_display(-50., -50., [below_right, LEFT]), Some(1));
        assert_eq!(nearest_display(4000., 2500., [LEFT, below_right]), Some(3));
    }

    #[test]
    fn transient_modifier_keycodes_extracts_stuck_mods_and_ignores_caps_lock() {
        let stuck = CGEventFlags::CGEventFlagShift
            | CGEventFlags::CGEventFlagCommand
            | CGEventFlags::CGEventFlagAlphaShift
            | CGEventFlags::CGEventFlagNonCoalesced;
        assert_eq!(
            transient_modifier_keycodes(stuck),
            vec![MAC_KEY_LEFT_SHIFT, MAC_KEY_LEFT_COMMAND]
        );

        let all = CGEventFlags::CGEventFlagShift
            | CGEventFlags::CGEventFlagControl
            | CGEventFlags::CGEventFlagAlternate
            | CGEventFlags::CGEventFlagCommand;
        assert_eq!(
            transient_modifier_keycodes(all),
            vec![
                MAC_KEY_LEFT_SHIFT,
                MAC_KEY_LEFT_CONTROL,
                MAC_KEY_LEFT_OPTION,
                MAC_KEY_LEFT_COMMAND,
            ]
        );

        assert!(
            transient_modifier_keycodes(
                CGEventFlags::CGEventFlagAlphaShift | CGEventFlags::CGEventFlagNonCoalesced
            )
            .is_empty()
        );
    }

    #[test]
    fn user_activity_throttling_wakes_immediately_and_rate_limits() {
        let t0 = Instant::now();
        assert!(should_declare_user_activity(true, None, t0));
        assert!(should_declare_user_activity(false, None, t0));

        assert!(!should_declare_user_activity(
            true,
            Some(t0),
            t0 + Duration::from_millis(500)
        ));
        assert!(should_declare_user_activity(
            true,
            Some(t0),
            t0 + DISPLAY_WAKE_RETRY_INTERVAL
        ));

        assert!(!should_declare_user_activity(
            false,
            Some(t0),
            t0 + Duration::from_secs(10)
        ));
        assert!(should_declare_user_activity(
            false,
            Some(t0),
            t0 + DISPLAY_KEEP_AWAKE_INTERVAL
        ));
    }

    #[test]
    fn cleanup_events_do_not_count_as_user_activity() {
        assert!(is_user_activity_event(&Event::Pointer(
            PointerEvent::Motion {
                time: 0,
                dx: 1.0,
                dy: 0.0,
            }
        )));
        assert!(is_user_activity_event(&Event::Keyboard(
            KeyboardEvent::Key {
                time: 0,
                key: 30,
                state: 1,
            }
        )));
        assert!(!is_user_activity_event(&Event::Keyboard(
            KeyboardEvent::Key {
                time: 0,
                key: 30,
                state: 0,
            }
        )));
        assert!(!is_user_activity_event(&Event::Keyboard(
            KeyboardEvent::Modifiers {
                depressed: 0,
                latched: 0,
                locked: 0,
                group: 0,
            }
        )));
    }

    #[test]
    fn caps_lock_unlock_survives_xkb_depressed_lock_mask() {
        let mods = Cell::new(XMods::empty());
        let caps = scancode::Linux::KeyCapsLock as u32;
        let lock_bit = XMods::LockMask.bits();

        // 1st press: toggles LockMask on; XKB sends depressed=LockMask, locked=LockMask.
        assert!(update_modifiers(&mods, caps, 1));
        assert_eq!(mods.get(), XMods::LockMask);
        set_modifiers(&mods, lock_bit, 0, lock_bit, 0);
        assert_eq!(mods.get(), XMods::LockMask);

        // 1st release: stays locked.
        assert!(update_modifiers(&mods, caps, 0));
        assert_eq!(mods.get(), XMods::LockMask);
        set_modifiers(&mods, 0, 0, lock_bit, 0);
        assert_eq!(mods.get(), XMods::LockMask);

        // 2nd press: toggles LockMask off; XKB still reports depressed=LockMask while held.
        assert!(update_modifiers(&mods, caps, 1));
        assert_eq!(mods.get(), XMods::empty());
        set_modifiers(&mods, lock_bit, 0, 0, 0);
        assert_eq!(mods.get(), XMods::empty());

        // 2nd release: remains unlocked.
        assert!(update_modifiers(&mods, caps, 0));
        assert_eq!(mods.get(), XMods::empty());
        set_modifiers(&mods, 0, 0, 0, 0);
        assert_eq!(mods.get(), XMods::empty());
    }

    #[test]
    fn reconcile_clears_latched_released_modifiers_and_ignores_unrelated_flags() {
        // After Ctrl+Cmd+Q lockscreen, Ctrl stayed latched while Cmd cleared and
        // physical Shift might be held independently on the Mac keyboard.
        let pending = XMods::ControlMask | XMods::Mod4Mask;
        let system = CGEventFlags::CGEventFlagControl | CGEventFlags::CGEventFlagShift;
        let (still_pending, keycodes) =
            plan_modifier_reconcile(pending, XMods::empty(), system);
        assert_eq!(still_pending, XMods::ControlMask);
        assert_eq!(keycodes, vec![MAC_KEY_LEFT_CONTROL]);

        // Once WindowServer clears Ctrl, pending drains to empty.
        let (still_pending, keycodes) =
            plan_modifier_reconcile(still_pending, XMods::empty(), CGEventFlags::CGEventFlagShift);
        assert_eq!(still_pending, XMods::empty());
        assert!(keycodes.is_empty());

        // Actively held remote Ctrl must not be cleared.
        let (still_pending, keycodes) = plan_modifier_reconcile(
            XMods::ControlMask,
            XMods::ControlMask,
            CGEventFlags::CGEventFlagControl,
        );
        assert_eq!(still_pending, XMods::empty());
        assert!(keycodes.is_empty());
    }

    #[test]
    fn virtual_cursor_accumulates_subpixel_deltas_without_rereading_windowserver() {
        let mut cursor = VirtualCursor::default();
        let t0 = Instant::now();
        let mut sys_reads = 0;
        let clamp = |x: f64, y: f64, dx: f64, dy: f64| (x + dx, y + dy);

        let mut total_int_dx = 0;
        let mut total_int_dy = 0;
        let mut last_pos = CGPoint::new(0.0, 0.0);

        for i in 0..10 {
            let now = t0 + Duration::from_millis(i);
            let (pos, int_dx, int_dy) = cursor
                .advance(
                    now,
                    0.4,
                    -0.3,
                    || {
                        sys_reads += 1;
                        Some(CGPoint::new(100.0, 200.0))
                    },
                    clamp,
                )
                .unwrap();
            last_pos = pos;
            total_int_dx += int_dx;
            total_int_dy += int_dy;
        }

        // Only the first motion reads from WindowServer; subsequent rapid packets
        // accumulate locally even if WindowServer has not processed prior events yet.
        assert_eq!(sys_reads, 1);
        assert!((last_pos.x - 104.0).abs() < 1e-9);
        assert!((last_pos.y - 197.0).abs() < 1e-9);
        assert_eq!(total_int_dx, 4);
        assert_eq!(total_int_dy, -3);
    }

    #[test]
    fn virtual_cursor_resyncs_after_ttl_or_invalidate() {
        let mut cursor = VirtualCursor::default();
        let t0 = Instant::now();
        let clamp = |x: f64, y: f64, dx: f64, dy: f64| (x + dx, y + dy);

        let (pos, _, _) = cursor
            .advance(t0, 5.0, 0.0, || Some(CGPoint::new(10.0, 20.0)), clamp)
            .unwrap();
        assert_eq!((pos.x, pos.y), (15.0, 20.0));

        // After idle TTL elapses, pick up local trackpad/mouse movement from system.
        let (pos, _, _) = cursor
            .advance(
                t0 + CURSOR_CACHE_TTL,
                2.0,
                3.0,
                || Some(CGPoint::new(500.0, 600.0)),
                clamp,
            )
            .unwrap();
        assert_eq!((pos.x, pos.y), (502.0, 603.0));

        // Explicit invalidate (e.g. peer leave/enter) also forces a fresh system read.
        cursor.invalidate();
        let (pos, _, _) = cursor
            .advance(
                t0 + CURSOR_CACHE_TTL + Duration::from_millis(1),
                1.0,
                1.0,
                || Some(CGPoint::new(50.0, 60.0)),
                clamp,
            )
            .unwrap();
        assert_eq!((pos.x, pos.y), (51.0, 61.0));
    }

    #[test]
    fn virtual_cursor_button_uses_latest_virtual_position() {
        let mut cursor = VirtualCursor::default();
        let t0 = Instant::now();
        let clamp = |x: f64, y: f64, dx: f64, dy: f64| (x + dx, y + dy);

        cursor
            .advance(t0, 25.5, -10.5, || Some(CGPoint::new(100.0, 100.0)), clamp)
            .unwrap();

        let mut sys_reads = 0;
        let btn_loc = cursor
            .location_for_button(t0 + Duration::from_millis(2), || {
                sys_reads += 1;
                Some(CGPoint::new(100.0, 100.0))
            })
            .unwrap();
        assert_eq!(sys_reads, 0);
        assert_eq!((btn_loc.x, btn_loc.y), (125.5, 89.5));
    }

    #[test]
    fn motion_coalescer_flushes_first_immediately_then_batches_within_interval() {
        let mut coalescer = MotionCoalescer::default();
        let t0 = Instant::now();
        let clamp = |x: f64, y: f64, dx: f64, dy: f64| (x + dx, y + dy);

        // First motion after idle flushes immediately (zero added latency).
        assert_eq!(
            coalescer.push_motion(t0, 2.0, -1.0, CGEventType::MouseMoved),
            MotionAction::FlushNow
        );
        let (_, pos, dx, dy) = coalescer
            .take_pending(t0, || Some(CGPoint::new(100.0, 200.0)), clamp)
            .unwrap();
        assert_eq!((pos.x, pos.y, dx, dy), (102.0, 199.0, 2, -1));

        // Subsequent packets within 4ms schedule a single timer and coalesce deltas.
        assert_eq!(
            coalescer.push_motion(
                t0 + Duration::from_millis(1),
                1.5,
                0.5,
                CGEventType::MouseMoved
            ),
            MotionAction::ScheduleFlush(Duration::from_millis(3))
        );
        assert_eq!(
            coalescer.push_motion(
                t0 + Duration::from_millis(2),
                2.5,
                -0.5,
                CGEventType::MouseMoved
            ),
            MotionAction::Coalesced
        );
        assert_eq!(
            coalescer.push_motion(
                t0 + Duration::from_millis(3),
                3.0,
                1.0,
                CGEventType::MouseMoved
            ),
            MotionAction::Coalesced
        );

        // Scheduled timer fires at t0 + 4ms and emits the full combined delta in one event.
        let t_flush = t0 + MOTION_COALESCE_INTERVAL;
        let (_, pos, dx, dy) = coalescer
            .take_pending(t_flush, || Some(CGPoint::new(100.0, 200.0)), clamp)
            .unwrap();
        assert_eq!((pos.x, pos.y, dx, dy), (109.0, 200.0, 7, 1));
        assert!(
            coalescer
                .take_pending(t_flush, || Some(CGPoint::new(100.0, 200.0)), clamp)
                .is_none()
        );
    }

    #[test]
    fn motion_coalescer_flushes_pending_before_button_click() {
        let mut coalescer = MotionCoalescer::default();
        let t0 = Instant::now();
        let clamp = |x: f64, y: f64, dx: f64, dy: f64| (x + dx, y + dy);

        assert_eq!(
            coalescer.push_motion(t0, 5.0, 0.0, CGEventType::MouseMoved),
            MotionAction::FlushNow
        );
        coalescer
            .take_pending(t0, || Some(CGPoint::new(10.0, 20.0)), clamp)
            .unwrap();

        // Motion arrives 1ms later and is buffered, then a button click arrives at 2ms.
        assert_eq!(
            coalescer.push_motion(
                t0 + Duration::from_millis(1),
                12.0,
                -4.0,
                CGEventType::MouseMoved
            ),
            MotionAction::ScheduleFlush(Duration::from_millis(3))
        );
        let t_click = t0 + Duration::from_millis(2);
        let (_, pos, dx, dy) = coalescer
            .take_pending(t_click, || Some(CGPoint::new(10.0, 20.0)), clamp)
            .unwrap();
        assert_eq!((pos.x, pos.y, dx, dy), (27.0, 16.0, 12, -4));

        let btn_loc = coalescer
            .location_for_button(t_click, || Some(CGPoint::new(10.0, 20.0)))
            .unwrap();
        assert_eq!((btn_loc.x, btn_loc.y), (27.0, 16.0));
    }

    #[test]
    fn mouse_scaling_sanitizes_invalid_values() {
        use super::{CachedMouseScaling, sanitize_mouse_scaling};

        assert_eq!(sanitize_mouse_scaling(Some(1.5)), 1.5);
        assert_eq!(sanitize_mouse_scaling(None), 1.0);
        assert_eq!(sanitize_mouse_scaling(Some(0.0)), 1.0);
        assert_eq!(sanitize_mouse_scaling(Some(-1.0)), 1.0);
        assert_eq!(sanitize_mouse_scaling(Some(f64::NAN)), 1.0);
        assert_eq!(sanitize_mouse_scaling(Some(f64::INFINITY)), 1.0);

        let mut cached = CachedMouseScaling::new();
        let val = cached.get(Instant::now());
        assert!(val.is_finite() && val > 0.0);
    }
}
