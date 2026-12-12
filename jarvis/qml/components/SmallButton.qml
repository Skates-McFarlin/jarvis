import QtQuick
import QtQuick.Controls.Basic
import Jarvis 1.0

// Compact text button for cards and panels. tone: "primary" | "neutral" | "danger"
Button {
    id: control

    property string tone: "neutral"

    hoverEnabled: true
    padding: 0
    opacity: enabled ? 1.0 : 0.5

    background: Rectangle {
        radius: Theme.radiusSm
        color: control.tone === "primary"
               ? (control.hovered ? Theme.accentHover : Theme.accent)
               : (control.hovered ? Theme.bgHover : "transparent")
        border.width: control.tone === "primary" ? 0 : 1
        border.color: Theme.borderSubtle
    }
    contentItem: Text {
        textFormat: Text.PlainText
        text: control.text
        color: control.tone === "primary" ? Theme.textOnAccent
                                          : (control.tone === "danger" ? Theme.danger : Theme.textPrimary)
        font.family: Theme.fontSans
        font.pixelSize: Theme.fontSizeXs
        font.weight: control.tone === "primary" ? Font.DemiBold : Font.Normal
        leftPadding: 10
        rightPadding: 10
        topPadding: 4
        bottomPadding: 4
        horizontalAlignment: Text.AlignHCenter
    }
}
