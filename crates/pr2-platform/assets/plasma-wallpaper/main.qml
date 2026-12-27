// Transparent Plasma wallpaper type for pr2's external layer-shell / desktop
// window. Desktop icons, widgets and the desktop context menu stay owned by
// Plasma, while the pr2 wallpaper rendered underneath shows through.
import QtQuick
import QtQuick.Window
import org.kde.plasma.plasmoid

WallpaperItem {
    id: root

    // DesktopView exposes screenToFollow; the lock screen does not and keeps
    // its own opaque window.
    readonly property var desktopView: {
        const view = root.Window.window;
        return view && "screenToFollow" in view ? view : null;
    }

    function makeDesktopTransparent() {
        const view = desktopView;
        if (!view) {
            return;
        }
        if (view.color.a !== 0) {
            view.color = "transparent";
            // Qt marks a surface opaque only when it is first mapped. Close
            // and re-map once so KWin drops the opaque area of Plasma's window.
            if (view.visible) {
                view.close();
                view.visible = true;
            }
        }
        if (configuration.LoadedToken !== configuration.ExpectedToken) {
            configuration.LoadedToken = configuration.ExpectedToken;
            configuration.writeConfig();
        }
    }

    onDesktopViewChanged: makeDesktopTransparent()
    Component.onCompleted: makeDesktopTransparent()
}
