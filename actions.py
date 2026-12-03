"""
actions.py
Cross-platform system action executor triggered by hand gesture commands.
Includes screenshot capture with mss, application opening (Brave, system settings),
window switching (Alt+Tab), and safe active window closing (WM_CLOSE). All in English.
"""

import os
import sys
import subprocess
import time
import webbrowser
from datetime import datetime
from pathlib import Path

# Screenshots directory
SCREENSHOTS_DIR = Path(__file__).resolve().parent / "screenshots"
os.makedirs(SCREENSHOTS_DIR, exist_ok=True)
CAPTURES_DIR = SCREENSHOTS_DIR  # Backward compatibility alias


def take_screenshot() -> tuple[bool, str]:
    """Capture full desktop screenshot using mss with fallback, saved to screenshots/ folder."""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = SCREENSHOTS_DIR / f"screenshot_{timestamp}.png"

    try:
        import mss
        with mss.MSS() as sct:
            sct.shot(output=str(filename))
        return True, f"Screenshot saved: {filename.name}"
    except Exception as err_mss:
        try:
            from PIL import ImageGrab
            img = ImageGrab.grab()
            img.save(str(filename))
            return True, f"Screenshot saved: {filename.name}"
        except Exception:
            try:
                import pyautogui
                pyautogui.screenshot(str(filename))
                return True, f"Screenshot saved: {filename.name}"
            except Exception as err_all:
                return False, f"Screenshot error: {err_mss}"


def open_brave() -> tuple[bool, str]:
    """Open Brave browser in a cross-platform manner."""
    platform = sys.platform

    if platform.startswith("win"):
        candidate_paths = [
            os.path.expandvars(r"%ProgramFiles%\BraveSoftware\Brave-Browser\Application\brave.exe"),
            os.path.expandvars(r"%ProgramFiles(x86)%\BraveSoftware\Brave-Browser\Application\brave.exe"),
            os.path.expandvars(r"%LocalAppData%\BraveSoftware\Brave-Browser\Application\brave.exe"),
        ]
        for p in candidate_paths:
            if os.path.exists(p):
                subprocess.Popen([p])
                return True, "Brave browser opened"

        try:
            os.startfile("brave")
            return True, "Brave command launched"
        except Exception:
            pass

    elif platform.startswith("darwin"):
        try:
            subprocess.Popen(["open", "-a", "Brave Browser"])
            return True, "Brave Browser opened"
        except Exception:
            pass

    else:
        for cmd in ["brave-browser", "brave"]:
            try:
                subprocess.Popen([cmd])
                return True, "Brave opened"
            except FileNotFoundError:
                continue

    try:
        webbrowser.open("https://www.google.com")
        return True, "Brave not found; opened default browser"
    except Exception as e:
        return False, f"Browser open error: {e}"


def open_settings() -> tuple[bool, str]:
    """Open system settings in a cross-platform manner."""
    platform = sys.platform

    try:
        if platform.startswith("win"):
            os.startfile("ms-settings:")
            return True, "Windows Settings opened"
        elif platform.startswith("darwin"):
            subprocess.Popen(["open", "x-apple.systempreferences:"])
            return True, "macOS System Settings opened"
        else:
            for cmd in ["gnome-control-center", "systemsettings5", "xfce4-settings-manager"]:
                try:
                    subprocess.Popen([cmd])
                    return True, "System Settings opened"
                except FileNotFoundError:
                    continue
            return False, "Linux settings manager not found"
    except Exception as e:
        return False, f"Settings open error: {e}"


def switch_window() -> tuple[bool, str]:
    """Switch active window (Alt+Tab)."""
    try:
        import pyautogui
        pyautogui.hotkey("alt", "tab")
        return True, "Switched window (Alt+Tab)"
    except Exception:
        pass

    try:
        from pynput.keyboard import Controller, Key
        kb = Controller()
        kb.press(Key.alt)
        kb.press(Key.tab)
        time.sleep(0.05)
        kb.release(Key.tab)
        kb.release(Key.alt)
        return True, "Switched window (pynput)"
    except Exception as e:
        return False, f"Window switch error: {e}"


def get_foreground_window_info() -> tuple[any, str]:
    """Retrieve foreground window handle and title safely."""
    platform = sys.platform
    if platform.startswith("win"):
        try:
            import win32gui
            hwnd = win32gui.GetForegroundWindow()
            if hwnd and win32gui.IsWindow(hwnd):
                title = win32gui.GetWindowText(hwnd).strip()
                return hwnd, title
        except Exception:
            pass
    return None, ""


def close_active_window() -> tuple[bool, str]:
    """
    Safely close ONLY the currently focused (foreground) window.
    Safety checks ensure desktop, taskbar, system shell, or app's own window are never closed.
    """
    platform = sys.platform
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    # Protected window class names and titles
    PROTECTED_CLASSES = {
        "Progman", "WorkerW", "Shell_TrayWnd", "Shell_SecondaryTrayWnd",
        "Windows.UI.Core.CoreWindow", "CabinetWClass", "ConsoleWindowClass",
        "CASCADIA_HOSTING_WINDOW_CLASS", "PseudoConsoleWindow", "WindowsTerminal"
    }

    if platform.startswith("win"):
        try:
            import win32gui
            import win32con
            import win32process

            hwnd = win32gui.GetForegroundWindow()
            if not hwnd or not win32gui.IsWindow(hwnd):
                return False, "No active foreground window detected"

            title = win32gui.GetWindowText(hwnd).strip()

            # Safety Rule 0: Never close this application's own process or caller console
            try:
                _, window_pid = win32process.GetWindowThreadProcessId(hwnd)
                curr_pid = os.getpid()
                if window_pid == curr_pid:
                    print(f"[ACTION LOG] {timestamp} - Ignored close request on camera app itself (PID: {window_pid})")
                    return False, "Cannot close camera app window"

                try:
                    import psutil
                    parent_pid = psutil.Process(curr_pid).ppid()
                    if window_pid == parent_pid:
                        print(f"[ACTION LOG] {timestamp} - Ignored close request on launcher console (PID: {window_pid})")
                        return False, "Cannot close camera app console"
                except Exception:
                    pass
            except Exception:
                pass

            try:
                cls_name = win32gui.GetClassName(hwnd).strip()
            except Exception:
                cls_name = ""

            # Safety Rule 1: Never close desktop, taskbar or system shell
            if cls_name in PROTECTED_CLASSES:
                print(f"[ACTION LOG] {timestamp} - Ignored close request on protected system window: '{cls_name}'")
                return False, f"Cannot close protected window ({cls_name})"

            # Safety Rule 2: Never close this application's own window by title
            title_lower = title.lower()
            if any(term in title_lower for term in ["object tracker", "vision ai", "vision intelligence", "palantir"]):
                print(f"[ACTION LOG] {timestamp} - Ignored close request on camera app window: '{title}'")
                return False, "Cannot close camera app window"

            if not title:
                return False, "Window has no title; ignoring close request for safety"

            # Send WM_CLOSE gracefully (allows apps to prompt to save unsaved work)
            win32gui.PostMessage(hwnd, win32con.WM_CLOSE, 0, 0)
            log_entry = f"[ACTION LOG] {timestamp} - Closed active window: '{title}' (HWND: {hwnd})"
            print(log_entry)
            return True, f"Closed: {title[:24]}"

        except Exception as e:
            return False, f"Error closing window on Windows: {e}"

    elif platform.startswith("darwin"):
        try:
            subprocess.run(
                [
                    "osascript",
                    "-e",
                    'tell application "System Events" to tell (first process whose frontmost is true) to keystroke "w" using command down',
                ],
                check=True,
            )
            log_entry = f"[ACTION LOG] {timestamp} - Sent Cmd+W to frontmost application"
            print(log_entry)
            return True, "Frontmost window closed"
        except Exception as e:
            return False, f"Error closing window on macOS: {e}"

    else:
        # Linux
        for cmd in [["wmctrl", "-c", ":ACTIVE:"], ["xdotool", "getactivewindow", "windowclose"]]:
            try:
                subprocess.run(cmd, check=True)
                log_entry = f"[ACTION LOG] {timestamp} - Closed active window on Linux"
                print(log_entry)
                return True, "Active window closed"
            except (FileNotFoundError, subprocess.CalledProcessError):
                continue
        return False, "Install wmctrl or xdotool to enable window closing on Linux"


def _hotkey(*keys: str) -> tuple[bool, str]:
    try:
        import pyautogui
        pyautogui.hotkey(*keys)
        return True, f"Sent {'+'.join(keys)}"
    except Exception as exc:
        return False, f"Hotkey error ({'+'.join(keys)}): {exc}"


def _press_key(key: str, label: str) -> tuple[bool, str]:
    try:
        import pyautogui
        pyautogui.press(key)
        return True, label
    except Exception as exc:
        return False, f"Key press error ({key}): {exc}"


def next_tab() -> tuple[bool, str]:
    """Switch to the next browser/editor tab (Ctrl+Tab)."""
    return _hotkey("ctrl", "tab")


def prev_tab() -> tuple[bool, str]:
    """Switch to the previous browser/editor tab (Ctrl+Shift+Tab)."""
    return _hotkey("ctrl", "shift", "tab")


def play_pause() -> tuple[bool, str]:
    """Toggle media playback."""
    return _press_key("playpause", "Media Play/Pause")


def volume_up() -> tuple[bool, str]:
    """Increase system volume."""
    return _press_key("volumeup", "Volume Up")


def volume_down() -> tuple[bool, str]:
    """Decrease system volume."""
    return _press_key("volumedown", "Volume Down")


def mute_audio() -> tuple[bool, str]:
    """Toggle system audio mute."""
    return _press_key("volumemute", "Mute Toggled")


def copy_selection() -> tuple[bool, str]:
    """Copy active selection (Ctrl+C)."""
    return _hotkey("ctrl", "c")


def paste_clipboard() -> tuple[bool, str]:
    """Paste from clipboard (Ctrl+V)."""
    return _hotkey("ctrl", "v")


# Action handlers registry (legacy handlers preserved intact)
ACTION_HANDLERS = {
    "screenshot": take_screenshot,
    "open_brave": open_brave,
    "open_settings": open_settings,
    "switch_window": switch_window,
    "close_active_window": close_active_window,
    "next_tab": next_tab,
    "prev_tab": prev_tab,
    "play_pause": play_pause,
    "volume_up": volume_up,
    "volume_down": volume_down,
    "mute": mute_audio,
    "copy": copy_selection,
    "paste": paste_clipboard,
}

# Metadata for customizable UI & OS gesture command mapping
AVAILABLE_ACTIONS = {
    "none": {"label": "None (Disabled)", "category": "none"},
    "app_next_section": {"label": "App: Next Navigation Tab", "category": "app"},
    "app_prev_section": {"label": "App: Previous Navigation Tab", "category": "app"},
    "app_toggle_overlays": {"label": "App: Toggle Tracking Overlays", "category": "app"},
    "app_toggle_fullscreen": {"label": "App: Toggle Fullscreen", "category": "app"},
    "app_toggle_pause_camera": {"label": "App: Pause / Resume Camera", "category": "app"},
    "app_capture_snapshot": {"label": "App: Save Clean Snapshot", "category": "app"},
    "app_cycle_preset": {"label": "App: Cycle Performance Preset", "category": "app"},
    "next_tab": {"label": "OS: Next Browser/App Tab (Ctrl+Tab)", "category": "os"},
    "prev_tab": {"label": "OS: Previous Tab (Ctrl+Shift+Tab)", "category": "os"},
    "switch_window": {"label": "OS: Switch Window (Alt+Tab)", "category": "os"},
    "screenshot": {"label": "OS: Capture Desktop Screenshot", "category": "os"},
    "open_brave": {"label": "OS: Open Browser", "category": "os"},
    "open_settings": {"label": "OS: Open System Settings", "category": "os"},
    "play_pause": {"label": "OS: Media Play / Pause", "category": "os"},
    "volume_up": {"label": "OS: Volume Up", "category": "os"},
    "volume_down": {"label": "OS: Volume Down", "category": "os"},
    "mute": {"label": "OS: Mute Audio", "category": "os"},
    "copy": {"label": "OS: Copy (Ctrl+C)", "category": "os"},
    "paste": {"label": "OS: Paste (Ctrl+V)", "category": "os"},
    "close_active_window": {"label": "OS: Close Active Window", "category": "os"},
}


def execute_action(action_name: str) -> tuple[bool, str]:
    """Execute action by identifier."""
    if not action_name or action_name == "none":
        return True, "No action assigned"
    handler = ACTION_HANDLERS.get(action_name)
    if not handler:
        return False, f"Unknown action: {action_name}"

    try:
        return handler()
    except Exception as e:
        return False, f"Error executing {action_name}: {e}"
