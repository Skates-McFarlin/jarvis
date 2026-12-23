import QtQuick
import QtQuick.Controls.Basic
import QtQuick.Layouts
import Jarvis 1.0
import Jarvis.Bridge 1.0
import "../components"

Item {
    id: dock

    property bool compactMode: false
    signal openModelDiagnostics()
    signal openCommandPalette()

    implicitHeight: container.implicitHeight + 16

    Rectangle {
        id: container
        // Beside an open panel there is no room for every control, so the mode selector shows one mode at a time.
        readonly property bool narrow: width < 420
        width: Math.min(Theme.streamMaxWidth, parent.width - 28)
        anchors.horizontalCenter: parent.horizontalCenter
        anchors.bottom: parent.bottom
        anchors.bottomMargin: 14
        implicitHeight: innerCol.implicitHeight + 16
        radius: Theme.radiusLg
        color: Theme.bgElevated
        border.width: inputField.activeFocus ? 1.5 : 1
        border.color: inputField.activeFocus ? Theme.accent : Theme.borderSubtle

        Behavior on border.color {
            ColorAnimation { duration: Theme.animNormal; easing.type: Easing.OutCubic }
        }

        ColumnLayout {
            id: innerCol
            anchors.left: parent.left
            anchors.right: parent.right
            anchors.top: parent.top
            anchors.margins: 10
            spacing: 8

            CodeStrip {
                objectName: "codeStrip"
                visible: ComposerVM.codeMode
                Layout.fillWidth: true
            }

            // What the current run is doing
            RowLayout {
                objectName: "runProgress"
                visible: ComposerVM.progress.length > 0
                Layout.fillWidth: true
                spacing: 6

                Rectangle {
                    Layout.leftMargin: 4
                    width: 6
                    height: 6
                    radius: 3
                    color: Theme.accent
                }
                Text {
                    textFormat: Text.PlainText
                    text: ComposerVM.progress
                    color: Theme.textSecondary
                    font.family: Theme.fontSans
                    font.pixelSize: Theme.fontSizeXs
                    elide: Text.ElideMiddle
                    Layout.fillWidth: true
                }
                Text {
                    textFormat: Text.PlainText
                    text: "Esc to stop"
                    color: Theme.textMuted
                    font.family: Theme.fontSans
                    font.pixelSize: Theme.fontSizeXs
                    Layout.rightMargin: 4
                }
            }

            // Attachment chips row
            Flow {
                visible: ComposerVM.attachments.length > 0
                Layout.fillWidth: true
                spacing: 6

                Repeater {
                    model: ComposerVM.attachments
                    delegate: PillBadge {
                        text: modelData.name
                        iconName: "paperclip"
                        tone: "accent"
                        clickable: true
                        tooltipText: "Remove " + modelData.path
                        onClicked: ComposerVM.removeAttachment(index)
                    }
                }
            }

            // Messages that wait for the current run
            Repeater {
                model: ComposerVM.queue
                delegate: RowLayout {
                    id: queued
                    required property var modelData
                    Layout.fillWidth: true
                    spacing: 6

                    PillBadge {
                        text: queued.modelData.kind === "redirect" ? "Redirect" : "After this"
                        tone: queued.modelData.kind === "redirect" ? "accent" : "neutral"
                        tooltipText: queued.modelData.kind === "redirect"
                                     ? "Used after the current step, or sent next if the run ends first"
                                     : "Sent when the run has finished"
                    }
                    Text {
                        textFormat: Text.PlainText
                        text: queued.modelData.text.replace(/\s+/g, " ")
                        color: Theme.textSecondary
                        font.family: Theme.fontSans
                        font.pixelSize: Theme.fontSizeSm
                        elide: Text.ElideRight
                        Layout.fillWidth: true
                    }
                    IconButton {
                        iconName: "edit"
                        iconSize: 12
                        buttonSize: 22
                        tooltipText: "Edit"
                        onClicked: ComposerVM.editQueued(queued.modelData.id)
                    }
                    IconButton {
                        iconName: "close"
                        iconSize: 12
                        buttonSize: 22
                        tooltipText: "Remove"
                        onClicked: ComposerVM.removeQueued(queued.modelData.id)
                    }
                }
            }

            // Shown while the next send replaces an earlier message
            RowLayout {
                visible: ComposerVM.isEditing
                Layout.fillWidth: true
                spacing: 6

                LucideIcon { name: "edit"; size: 12; color: Theme.accent }
                Text {
                    textFormat: Text.PlainText
                    text: "Editing an earlier message. The old version is kept."
                    color: Theme.textSecondary
                    font.family: Theme.fontSans
                    font.pixelSize: Theme.fontSizeXs
                    elide: Text.ElideRight
                    Layout.fillWidth: true
                }
                IconButton {
                    iconName: "close"
                    iconSize: 12
                    buttonSize: 20
                    tooltipText: "Cancel edit"
                    onClicked: ComposerVM.cancelEditing()
                }
            }

            SlashMenu {
                id: slashMenu
                objectName: "slashMenu"
                visible: count > 0
                Layout.fillWidth: true
            }

            // Multi-line input area
            Flickable {
                Layout.fillWidth: true
                Layout.preferredHeight: Math.min(140, Math.max(36, inputField.implicitHeight + 4))
                contentWidth: width
                contentHeight: inputField.implicitHeight
                clip: true
                boundsBehavior: Flickable.StopAtBounds
                // A mouse drag selects text instead of scrolling; the wheel still scrolls.
                acceptedButtons: Qt.NoButton

                TextArea {
                    id: inputField
                    objectName: "composerInput"
                    width: parent.width
                    text: ComposerVM.text
                    placeholderText: ComposerVM.isBusy ? "Enter redirects this run · Alt+Enter sends after it"
                                                       : "Message Jarvis… (/ for commands)"
                    placeholderTextColor: Theme.textMuted
                    color: Theme.textPrimary
                    selectionColor: Theme.accentSoft
                    selectedTextColor: Theme.textPrimary
                    font.family: Theme.fontSans
                    font.pixelSize: Theme.fontSizeBody
                    wrapMode: TextEdit.Wrap
                    padding: 4
                    background: Item {}

                    onTextChanged: ComposerVM.setText(text)
                    Connections {
                        target: ComposerVM
                        function onFocusRequested() {
                            inputField.forceActiveFocus()
                            inputField.cursorPosition = inputField.length
                        }
                    }
                    // Esc closes the menu first, then stops the run, then leaves an edit.
                    Keys.onEscapePressed: (event) => {
                        if (slashMenu.visible) ComposerVM.closeMenu()
                        else if (ComposerVM.isBusy) ComposerVM.cancel()
                        else if (ComposerVM.isEditing) ComposerVM.cancelEditing()
                        else event.accepted = false
                    }
                    Keys.onUpPressed: (event) => {
                        if (slashMenu.visible) slashMenu.decrementCurrentIndex()
                        else event.accepted = false
                    }
                    Keys.onDownPressed: (event) => {
                        if (slashMenu.visible) slashMenu.incrementCurrentIndex()
                        else event.accepted = false
                    }
                    Keys.onTabPressed: (event) => {
                        if (slashMenu.visible) ComposerVM.chooseMenuItem(slashMenu.currentIndex)
                        else event.accepted = false
                    }
                    Keys.onReturnPressed: (event) => {
                        if (event.modifiers & Qt.ShiftModifier) {
                            event.accepted = false
                        } else {
                            event.accepted = true
                            if (slashMenu.visible) ComposerVM.chooseMenuItem(slashMenu.currentIndex)
                            else if (event.modifiers & Qt.AltModifier) ComposerVM.sendAfter()
                            else ComposerVM.send()
                        }
                    }
                }
            }

            // Unified bottom control bar inside the floating dock
            RowLayout {
                Layout.fillWidth: true
                spacing: container.narrow ? 3 : 6

                // Left media / capture actions
                IconButton {
                    iconName: "mic"
                    iconSize: 15
                    buttonSize: 28
                    tooltipText: "Talk, then press again to send (Ctrl+Shift+F9)"
                    onClicked: ComposerVM.triggerVoice()
                }
                IconButton {
                    id: voiceMenuBtn
                    iconName: OverlayVM.voiceMuted ? "volume_off" : "volume_on"
                    iconSize: 15
                    buttonSize: 28
                    active: OverlayVM.wakeEnabled
                    tooltipText: "Voice settings"
                    onClicked: voicePopup.visible ? voicePopup.close() : voicePopup.open()

                    VoiceSettingsPopup {
                        id: voicePopup
                        y: -height - 8
                    }
                    Connections {
                        target: OverlayVM
                        function onVoiceSettingsRequested() { voicePopup.open() }
                    }
                }
                IconButton {
                    iconName: "camera"
                    iconSize: 15
                    buttonSize: 28
                    tooltipText: "Capture a window or monitor (Ctrl+Alt+Shift+S for the one behind Jarvis)"
                    onClicked: capturePopup.visible ? capturePopup.close() : capturePopup.open()

                    CapturePopup {
                        id: capturePopup
                        y: -height - 8
                    }
                }
                IconButton {
                    iconName: "paperclip"
                    iconSize: 15
                    buttonSize: 28
                    tooltipText: "Attach file"
                    onClicked: ComposerVM.triggerAttachFile()
                }

                // Segmented Auto / Quick / Deep selector (no redundant "Mode:" label)
                Rectangle {
                    implicitHeight: 26
                    implicitWidth: modeRow.implicitWidth + 6
                    radius: Theme.radiusPill
                    color: Theme.bgCanvas
                    border.width: 1
                    border.color: Theme.borderSubtle

                    RowLayout {
                        id: modeRow
                        anchors.centerIn: parent
                        spacing: 2

                        Repeater {
                            model: [
                                { id: "auto", label: "Auto" },
                                { id: "quick", label: "Quick" },
                                { id: "deep", label: "Deep" }
                            ]
                            delegate: AbstractButton {
                                id: mBtn
                                readonly property bool selected: ComposerVM.mode === modelData.id
                                visible: selected || !container.narrow
                                implicitHeight: 20
                                implicitWidth: mLabel.implicitWidth + 14
                                hoverEnabled: true
                                onClicked: ComposerVM.setMode(!container.narrow ? modelData.id
                                    : ({ auto: "quick", quick: "deep", deep: "auto" })[modelData.id])

                                background: Rectangle {
                                    radius: Theme.radiusPill
                                    color: mBtn.selected ? Theme.bgElevated : (mBtn.hovered ? Theme.bgHover : "transparent")
                                    Behavior on color {
                                        ColorAnimation { duration: Theme.animFast; easing.type: Easing.OutCubic }
                                    }
                                }
                                contentItem: Text {
                                    textFormat: Text.PlainText
                                    id: mLabel
                                    text: modelData.label
                                    color: mBtn.selected ? Theme.textPrimary : Theme.textMuted
                                    font.family: Theme.fontSans
                                    font.pixelSize: Theme.fontSizeXs
                                    font.weight: mBtn.selected ? Font.DemiBold : Font.Normal
                                    horizontalAlignment: Text.AlignHCenter
                                    verticalAlignment: Text.AlignVCenter
                                }
                            }
                        }
                    }
                }

                // Thinking toggle: instant on/off without reloading the model
                PillBadge {
                    objectName: "thinkingTogglePill"
                    visible: AppState.supportsThinking && container.width > 360
                    text: AppState.thinkingEnabled ? "Think" : "No Think"
                    iconName: AppState.thinkingEnabled ? "sparkle" : ""
                    tone: AppState.thinkingEnabled ? "accent" : "neutral"
                    clickable: true
                    tooltipText: AppState.thinkingEnabled
                                 ? "Thinking is on. Click to turn off when the model overthinks."
                                 : "Thinking is off. Click to allow thinking on complex or Deep turns."
                    onClicked: AppState.toggleThinking()
                }

                // Plan mode: only read until a plan is approved
                PillBadge {
                    objectName: "planModePill"
                    visible: !ComposerVM.codeMode  // The strip above has the coding agent's modes.
                    text: "Plan"
                    iconName: ComposerVM.planMode ? "check" : ""
                    tone: ComposerVM.planMode ? "accent" : "neutral"
                    clickable: true
                    tooltipText: ComposerVM.planMode
                                 ? "Plan mode is on: Jarvis only reads until you approve a plan. Click to turn it off."
                                 : "Turn on plan mode: Jarvis only reads until you approve a plan"
                    onClicked: ComposerVM.setPlanMode(!ComposerVM.planMode)
                }

                // Code mode: route main chat turns through the unified CodingAgent
                PillBadge {
                    objectName: "codeModePill"
                    text: "Code"
                    iconName: ComposerVM.codeMode ? "check" : ""
                    tone: ComposerVM.codeMode ? "accent" : "neutral"
                    clickable: true
                    tooltipText: ComposerVM.codeMode
                                 ? ("Code mode is on (" + (WorkspaceVM.codeFolder || "choose folder")
                                    + "): chat turns run the unified coding agent with diffs, tests, MCP, and Chrome. Click to turn off.")
                                 : "Turn on Code mode to run the unified coding agent right in the main chat"
                    onClicked: ComposerVM.setCodeMode(!ComposerVM.codeMode)
                }

                // Clickable Role Preset Badge
                PillBadge {
                    visible: container.width > 540
                    text: ComposerVM.roleTag
                    tone: "accent"
                    clickable: true
                    tooltipText: "Role preset: " + ComposerVM.roleLabel + " (click to cycle)"
                    onClicked: ComposerVM.cycleRolePreset()
                }

                Item { Layout.fillWidth: true }

                // Model pill (hidden in narrow compact widths to prevent clipping)
                PillBadge {
                    id: modelPill
                    visible: !dock.compactMode && container.width > 660
                    text: AppState.modelName
                    iconName: "cpu"
                    tone: modelPickerPopup.visible ? "accent" : "neutral"
                    monospace: true
                    clickable: true
                    tooltipText: "Switch model (" + AppState.modelPillText + ")"
                    onClicked: {
                        if (AppState.availableModels.length > 0) {
                            if (modelPickerPopup.visible) modelPickerPopup.close()
                            else modelPickerPopup.open()
                        } else {
                            dock.openModelDiagnostics()
                        }
                    }

                    Popup {
                        id: modelPickerPopup
                        x: modelPill.width - width
                        y: -height - 8
                        width: 332
                        padding: 8
                        closePolicy: Popup.CloseOnEscape | Popup.CloseOnPressOutsideParent

                        background: Rectangle {
                            radius: Theme.radiusMd
                            color: Theme.bgElevated
                            border.width: 1
                            border.color: Theme.borderStrong
                        }

                        contentItem: ColumnLayout {
                            spacing: 4

                            RowLayout {
                                Layout.fillWidth: true
                                Layout.leftMargin: 6
                                Layout.rightMargin: 6
                                Layout.topMargin: 2
                                Layout.bottomMargin: 2

                                Text {
                                    textFormat: Text.PlainText
                                    text: "Local Models"
                                    color: Theme.textMuted
                                    font.family: Theme.fontSans
                                    font.pixelSize: Theme.fontSizeXs
                                    font.weight: Font.DemiBold
                                    Layout.fillWidth: true
                                }

                                Text {
                                    textFormat: Text.PlainText
                                    text: "100% Offline"
                                    color: Theme.success
                                    font.family: Theme.fontMono
                                    font.pixelSize: 10
                                }
                            }

                            Repeater {
                                model: AppState.availableModels
                                delegate: Rectangle {
                                    id: modelRow
                                    readonly property bool isReady: Boolean(modelData.downloaded)
                                    readonly property bool isDownloading: Boolean(modelData.downloading)
                                    readonly property bool canDelete: Boolean(modelData.canDelete)
                                    property bool confirmDelete: false
                                    Layout.fillWidth: true
                                    implicitHeight: mPickCol.implicitHeight + 12
                                    radius: Theme.radiusSm
                                    color: modelData.active
                                           ? Theme.accentSoft
                                           : (mPickMouse.containsMouse ? Theme.bgHover : "transparent")
                                    border.width: modelData.active ? 1 : 0
                                    border.color: Qt.alpha(Theme.accent, 0.45)
                                    opacity: (modelRow.isReady || modelRow.isDownloading) ? 1.0 : 0.86

                                    MouseArea {
                                        id: mPickMouse
                                        anchors.fill: parent
                                        hoverEnabled: true
                                        cursorShape: Qt.PointingHandCursor
                                        onClicked: {
                                            modelRow.confirmDelete = false
                                            if (modelRow.isDownloading) {
                                                AppState.cancelModelDownload(modelData.id)
                                            } else if (modelRow.isReady) {
                                                AppState.selectModel(modelData.id)
                                                modelPickerPopup.close()
                                            } else if (Boolean(modelData.downloadable)) {
                                                AppState.downloadModel(modelData.id)
                                            } else {
                                                AppState.selectModel(modelData.id)
                                            }
                                        }
                                    }

                                    ColumnLayout {
                                        id: mPickCol
                                        anchors.left: parent.left
                                        anchors.right: parent.right
                                        anchors.verticalCenter: parent.verticalCenter
                                        anchors.leftMargin: 8
                                        anchors.rightMargin: 8
                                        spacing: 3

                                        RowLayout {
                                            Layout.fillWidth: true
                                            spacing: 6

                                            Rectangle {
                                                width: 7
                                                height: 7
                                                radius: 4
                                                color: modelRow.isReady
                                                       ? Theme.success
                                                       : (modelRow.isDownloading ? Theme.accent : Theme.textMuted)
                                            }

                                            Text {
                                                textFormat: Text.PlainText
                                                text: modelData.name
                                                color: Theme.textPrimary
                                                font.family: Theme.fontSans
                                                font.pixelSize: Theme.fontSizeSm
                                                font.weight: modelData.active ? Font.DemiBold : Font.Normal
                                                elide: Text.ElideRight
                                                Layout.fillWidth: true
                                            }

                                            LucideIcon {
                                                visible: modelData.active
                                                name: "check"
                                                size: 13
                                                color: Theme.accent
                                            }

                                            Rectangle {
                                                visible: modelRow.canDelete
                                                implicitWidth: delBtnLabel.implicitWidth + 10
                                                implicitHeight: 20
                                                radius: 4
                                                color: modelRow.confirmDelete
                                                       ? Theme.danger
                                                       : (delBtnMouse.containsMouse ? Qt.alpha(Theme.danger, 0.22) : Qt.alpha(Theme.danger, 0.12))
                                                border.width: 1
                                                border.color: Qt.alpha(Theme.danger, modelRow.confirmDelete ? 0.9 : 0.45)

                                                Text {
                                                    textFormat: Text.PlainText
                                                    id: delBtnLabel
                                                    anchors.centerIn: parent
                                                    text: modelRow.confirmDelete ? "Confirm?" : "Remove"
                                                    color: modelRow.confirmDelete ? Theme.textOnAccent : Theme.danger
                                                    font.family: Theme.fontMono
                                                    font.pixelSize: 10
                                                    font.weight: Font.DemiBold
                                                }

                                                MouseArea {
                                                    id: delBtnMouse
                                                    anchors.fill: parent
                                                    hoverEnabled: true
                                                    cursorShape: Qt.PointingHandCursor
                                                    onClicked: {
                                                        if (modelRow.confirmDelete) {
                                                            modelRow.confirmDelete = false
                                                            AppState.deleteModel(modelData.id)
                                                        } else {
                                                            modelRow.confirmDelete = true
                                                        }
                                                    }
                                                }
                                            }

                                            Rectangle {
                                                visible: !modelRow.isReady && (Boolean(modelData.downloadable) || modelRow.isDownloading)
                                                implicitWidth: dlBtnLabel.implicitWidth + 12
                                                implicitHeight: 20
                                                radius: 4
                                                color: modelRow.isDownloading
                                                       ? Qt.alpha(Theme.danger, 0.16)
                                                       : Qt.alpha(Theme.accent, 0.16)
                                                border.width: 1
                                                border.color: modelRow.isDownloading
                                                              ? Qt.alpha(Theme.danger, 0.45)
                                                              : Qt.alpha(Theme.accent, 0.45)

                                                Text {
                                                    textFormat: Text.PlainText
                                                    id: dlBtnLabel
                                                    anchors.centerIn: parent
                                                    text: modelRow.isDownloading
                                                          ? "Cancel"
                                                          : ("Get " + (modelData.sizeLabel || ""))
                                                    color: modelRow.isDownloading ? Theme.danger : Theme.accent
                                                    font.family: Theme.fontMono
                                                    font.pixelSize: 10
                                                    font.weight: Font.DemiBold
                                                }
                                            }
                                        }

                                        Text {
                                            textFormat: Text.PlainText
                                            text: modelRow.isDownloading
                                                  ? (modelData.downloadDetail || "Downloading…")
                                                  : (modelData.architecture + " · " + (modelData.sizeLabel || "")
                                                     + (modelData.vision ? " · Vision" : "")
                                                     + (modelRow.isReady ? (" · " + (modelData.sourceLabel || "Offline")) : " · Not downloaded")
                                                     + (modelData.pending ? " · Queued" : ""))
                                            color: modelRow.isDownloading ? Theme.accent : Theme.textMuted
                                            font.family: Theme.fontMono
                                            font.pixelSize: Theme.fontSizeXs
                                            elide: Text.ElideRight
                                            Layout.fillWidth: true
                                        }

                                        Rectangle {
                                            visible: modelRow.isDownloading
                                            Layout.fillWidth: true
                                            height: 4
                                            radius: 2
                                            color: Theme.borderSubtle

                                            Rectangle {
                                                height: parent.height
                                                radius: 2
                                                width: Math.max(8, parent.width * Math.min(1.0, Math.max(0.0, Number(modelData.downloadProgress || 0))))
                                                color: Theme.accent
                                            }
                                        }
                                    }
                                }
                            }

                            Rectangle {
                                Layout.fillWidth: true
                                height: 1
                                color: Theme.borderSubtle
                                Layout.topMargin: 2
                                Layout.bottomMargin: 2
                            }

                            Rectangle {
                                Layout.fillWidth: true
                                implicitHeight: 28
                                radius: Theme.radiusSm
                                color: diagLinkMouse.containsMouse ? Theme.bgHover : "transparent"

                                RowLayout {
                                    anchors.fill: parent
                                    anchors.leftMargin: 8
                                    anchors.rightMargin: 8
                                    spacing: 6
                                    LucideIcon { name: "diagnostics"; size: 13; color: Theme.textSecondary }
                                    Text {
                                        textFormat: Text.PlainText
                                        text: "Hardware & Diagnostics…"
                                        color: Theme.textSecondary
                                        font.family: Theme.fontSans
                                        font.pixelSize: Theme.fontSizeXs
                                        Layout.fillWidth: true
                                    }
                                }

                                MouseArea {
                                    id: diagLinkMouse
                                    anchors.fill: parent
                                    hoverEnabled: true
                                    cursorShape: Qt.PointingHandCursor
                                    onClicked: {
                                        modelPickerPopup.close()
                                        dock.openModelDiagnostics()
                                    }
                                }
                            }
                        }
                    }
                }

                // Primary Send / Stop button
                AbstractButton {
                    id: sendBtn
                    // One size for both states so the bar does not shift when a reply starts or ends.
                    implicitHeight: 32
                    implicitWidth: 32
                    enabled: ComposerVM.isBusy || ComposerVM.canSend
                    hoverEnabled: true
                    onClicked: ComposerVM.isBusy ? ComposerVM.cancel() : ComposerVM.send()

                    ToolTip.visible: hovered
                    ToolTip.delay: 400
                    ToolTip.text: ComposerVM.isBusy ? "Stop (Esc)" : "Send (Enter)"

                    background: Rectangle {
                        radius: width / 2
                        color: ComposerVM.isBusy
                               ? (sendBtn.hovered ? Theme.bgHover : Theme.bgCanvas)
                               : (sendBtn.enabled ? (sendBtn.hovered ? Theme.accentHover : Theme.accent) : Theme.bgHover)
                        border.width: ComposerVM.isBusy ? 1 : 0
                        border.color: Theme.borderStrong
                        Behavior on color {
                            ColorAnimation { duration: Theme.animFast; easing.type: Easing.OutCubic }
                        }
                    }

                    // The button stretches contentItem, so centre the glyph inside it.
                    contentItem: Item {
                        // Stop: a filled square, the familiar "stop generating" glyph.
                        Rectangle {
                            visible: ComposerVM.isBusy
                            anchors.centerIn: parent
                            width: 10
                            height: 10
                            radius: 2
                            color: Theme.textPrimary
                        }
                        LucideIcon {
                            visible: !ComposerVM.isBusy
                            anchors.centerIn: parent
                            name: "send"
                            size: 15
                            color: sendBtn.enabled ? Theme.textOnAccent : Theme.textMuted
                        }
                    }
                }
            }
        }
    }
}
