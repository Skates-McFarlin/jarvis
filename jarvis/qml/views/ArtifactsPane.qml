import QtQuick
import QtQuick.Controls.Basic
import QtQuick.Layouts
import Jarvis 1.0
import Jarvis.Bridge 1.0
import "../components"

// Diffs, email drafts and CSV rows as objects to review, edit and approve.
Item {
    id: pane

    readonly property var current: ArtifactVM.current
    readonly property string kind: current.kind || ""
    readonly property bool canEdit: Boolean(current.canEdit)
    readonly property bool canEditText: Boolean(current.canEditText)

    function statusTone(status) {
        if (status === "pending") return "warning"
        if (status === "approved" || status === "saved") return "success"
        return status === "denied" ? "danger" : "neutral"
    }

    // ----------------------------------------------------------------------
    // Nothing open: start a code edit, or pick an artifact
    // ----------------------------------------------------------------------
    ColumnLayout {
        anchors.fill: parent
        visible: !ArtifactVM.isOpen
        spacing: 10

        Rectangle {
            Layout.fillWidth: true
            implicitHeight: codeCol.implicitHeight + 20
            radius: Theme.radiusSm
            color: Theme.bgElevated

            ColumnLayout {
                id: codeCol
                anchors.left: parent.left
                anchors.right: parent.right
                anchors.top: parent.top
                anchors.margins: 10
                spacing: 8

                RowLayout {
                    Layout.fillWidth: true
                    spacing: 6
                    Text {
                        textFormat: Text.PlainText
                        text: "Edit code"
                        color: Theme.textPrimary
                        font.family: Theme.fontSans
                        font.pixelSize: Theme.fontSizeSm
                        font.weight: Font.DemiBold
                        Layout.fillWidth: true
                    }
                    PillBadge {
                        Layout.maximumWidth: 200
                        text: WorkspaceVM.codeFolderName || "Choose folder"
                        iconName: "folder"
                        clickable: !WorkspaceVM.codeEditActive
                        tooltipText: WorkspaceVM.codeFolder || "Choose the project folder"
                        onClicked: WorkspaceVM.chooseCodeFolder()
                    }
                }

                PanelTextArea {
                    id: codeGoal
                    Layout.fillWidth: true
                    enabled: !WorkspaceVM.codeEditActive
                    placeholderText: "Describe the task. Unified agent uses edits, shell, MCP, Chrome Dev Bridge, and Vision."
                }

                RowLayout {
                    Layout.fillWidth: true
                    spacing: 6
                    Repeater {
                        model: [
                            { id: "plan", label: "Plan" },
                            { id: "ask", label: "Ask" },
                            { id: "auto_edit", label: "Auto-edit" }
                        ]
                        delegate: PillBadge {
                            text: modelData.label
                            tone: WorkspaceVM.codePermissionMode === modelData.id ? "accent" : "neutral"
                            clickable: !WorkspaceVM.codeEditActive
                            onClicked: WorkspaceVM.setCodePermissionMode(modelData.id)
                        }
                    }
                    Item { Layout.fillWidth: true }
                    PillBadge {
                        text: WorkspaceVM.chromeDevConnected ? "Chrome live" : "Chrome offline"
                        tone: WorkspaceVM.chromeDevConnected ? "success" : "neutral"
                        tooltipText: "Chrome Dev Bridge lets the coding agent inspect active tabs, console errors, and screenshots."
                    }
                }

                RowLayout {
                    Layout.fillWidth: true
                    spacing: 8
                    SmallButton {
                        visible: !WorkspaceVM.codeEditActive
                        text: WorkspaceVM.codingSessionTurns > 0 ? "Send follow-up" : "Run agent"
                        tone: "primary"
                        onClicked: {
                            if (WorkspaceVM.startCodingAgent(codeGoal.text)) {
                                codeGoal.text = ""
                            }
                        }
                    }
                    SmallButton {
                        visible: !WorkspaceVM.codeEditActive && WorkspaceVM.codingSessionTurns === 0
                        text: "Classic diff"
                        onClicked: WorkspaceVM.startCodeEdit(codeGoal.text)
                    }
                    SmallButton {
                        visible: !WorkspaceVM.codeEditActive && WorkspaceVM.codingSessionTurns > 0
                        text: "New session"
                        onClicked: WorkspaceVM.resetCodingAgent()
                    }
                    SmallButton {
                        visible: !WorkspaceVM.codeEditActive && WorkspaceVM.canUndoCodeEdit
                        text: "Undo"
                        onClicked: WorkspaceVM.undoLastCodeEdit()
                    }
                    SmallButton {
                        visible: WorkspaceVM.codeEditActive
                        text: "Stop"
                        tone: "danger"
                        onClicked: WorkspaceVM.stopCodeEdit()
                    }
                    Text {
                        textFormat: Text.PlainText
                        text: WorkspaceVM.codeEditStage
                        color: Theme.textMuted
                        font.family: Theme.fontSans
                        font.pixelSize: Theme.fontSizeXs
                        elide: Text.ElideRight
                        Layout.fillWidth: true
                    }
                }

                DiffText {
                    visible: WorkspaceVM.codeEditResult.length > 0
                    Layout.fillWidth: true
                    maximumHeight: 320
                    text: WorkspaceVM.codeEditResult
                }
            }
        }

        ListView {
            objectName: "artifactEntries"
            Layout.fillWidth: true
            Layout.fillHeight: true
            clip: true
            spacing: 6
            model: ArtifactVM.entries
            boundsBehavior: Flickable.StopAtBounds
            ScrollBar.vertical: ScrollBar { policy: ScrollBar.AsNeeded }

            delegate: Rectangle {
                width: ListView.view.width
                height: 48
                radius: Theme.radiusSm
                color: entryMouse.containsMouse ? Theme.bgHover : Theme.bgElevated
                border.width: 1
                border.color: modelData.status === "pending" ? Qt.alpha(Theme.warning, 0.5) : Theme.borderSubtle

                RowLayout {
                    anchors.fill: parent
                    anchors.leftMargin: 10
                    anchors.rightMargin: 10
                    spacing: 8

                    ColumnLayout {
                        Layout.fillWidth: true
                        spacing: 1
                        Text {
                            textFormat: Text.PlainText
                            text: modelData.title
                            color: Theme.textPrimary
                            font.family: Theme.fontSans
                            font.pixelSize: Theme.fontSizeSm
                            font.weight: Font.Medium
                            elide: Text.ElideRight
                            Layout.fillWidth: true
                        }
                        Text {
                            textFormat: Text.PlainText
                            visible: text.length > 0
                            text: modelData.detail
                            color: Theme.textMuted
                            font.family: Theme.fontSans
                            font.pixelSize: Theme.fontSizeXs
                            elide: Text.ElideRight
                            Layout.fillWidth: true
                        }
                    }
                    PillBadge { text: modelData.status; tone: pane.statusTone(modelData.status) }
                }
                MouseArea {
                    id: entryMouse
                    anchors.fill: parent
                    hoverEnabled: true
                    cursorShape: Qt.PointingHandCursor
                    onClicked: ArtifactVM.open(modelData.id)
                }
            }

            Text {
                textFormat: Text.PlainText
                visible: parent.count === 0
                width: parent.width - 24
                anchors.centerIn: parent
                horizontalAlignment: Text.AlignHCenter
                wrapMode: Text.Wrap
                text: "Code diffs, email drafts and CSV lists appear here for you to check."
                color: Theme.textMuted
                font.family: Theme.fontSans
                font.pixelSize: Theme.fontSizeSm
            }
        }
    }

    // ----------------------------------------------------------------------
    // One artifact
    // ----------------------------------------------------------------------
    ColumnLayout {
        anchors.fill: parent
        visible: ArtifactVM.isOpen
        spacing: 8

        RowLayout {
            Layout.fillWidth: true
            spacing: 6
            IconButton {
                iconName: "chevron_left"
                iconSize: 14
                buttonSize: 26
                tooltipText: "All artifacts. Your changes are kept."
                onClicked: ArtifactVM.close()
            }
            Text {
                textFormat: Text.PlainText
                text: pane.current.title || ""
                color: Theme.textPrimary
                font.family: Theme.fontSans
                font.pixelSize: Theme.fontSizeBody
                font.weight: Font.DemiBold
                wrapMode: Text.Wrap
                maximumLineCount: 3
                elide: Text.ElideRight
                Layout.fillWidth: true
            }
            PillBadge {
                visible: text.length > 0
                text: pane.current.status || ""
                tone: pane.statusTone(text)
            }
        }

        Text {
            textFormat: Text.PlainText
            visible: pane.kind !== "text" && text.length > 0
            text: pane.current.details || ""
            color: Theme.textSecondary
            font.family: Theme.fontSans
            font.pixelSize: Theme.fontSizeXs
            wrapMode: Text.Wrap
            maximumLineCount: 8
            elide: Text.ElideRight
            Layout.fillWidth: true
        }

        // A request or diff that cannot be edited
        DiffText {
            visible: pane.kind === "text"
            Layout.fillWidth: true
            Layout.fillHeight: true
            text: pane.kind === "text" ? (pane.current.details || "") : ""
        }

        // Files of a code edit
        ListView {
            objectName: "artifactFiles"
            visible: pane.kind === "diff"
            Layout.fillWidth: true
            Layout.fillHeight: true
            clip: true
            spacing: 8
            cacheBuffer: 1200
            boundsBehavior: Flickable.StopAtBounds
            model: pane.kind === "diff" ? ArtifactVM.items : null
            ScrollBar.vertical: ScrollBar { policy: ScrollBar.AsNeeded }

            delegate: Rectangle {
                id: fileCard
                required property int index
                required property var model
                readonly property bool editing: Boolean(model.editing)
                readonly property bool included: Boolean(model.included)
                width: ListView.view.width
                height: fileCol.implicitHeight + 16
                radius: Theme.radiusSm
                color: Theme.bgElevated
                border.width: 1
                border.color: model.edited ? Qt.alpha(Theme.accent, 0.6) : Theme.borderSubtle

                ColumnLayout {
                    id: fileCol
                    anchors.left: parent.left
                    anchors.right: parent.right
                    anchors.top: parent.top
                    anchors.margins: 8
                    spacing: 6

                    RowLayout {
                        Layout.fillWidth: true
                        spacing: 8
                        PanelCheckBox {
                            on: fileCard.included
                            enabled: pane.canEdit
                            tooltipText: on ? "Leave this file out" : "Include this file"
                            onClicked: ArtifactVM.setIncluded(fileCard.index, !on)
                        }
                        Text {
                            textFormat: Text.PlainText
                            text: fileCard.model.path || ""
                            color: fileCard.included ? Theme.textPrimary : Theme.textMuted
                            font.family: Theme.fontMono
                            font.pixelSize: Theme.fontSizeXs
                            elide: Text.ElideLeft
                            Layout.fillWidth: true
                        }
                        Text {
                            textFormat: Text.PlainText
                            text: {
                                var change = fileCard.model.change
                                var kind = change === "create" ? "new " : (change === "delete" ? "deleted " : "")
                                return kind + (fileCard.editing ? "" : (fileCard.model.stats || ""))
                            }
                            color: Theme.textMuted
                            font.family: Theme.fontMono
                            font.pixelSize: Theme.fontSizeXs
                        }
                        SmallButton {
                            visible: pane.canEditText && fileCard.model.change !== "delete" && fileCard.included
                            text: fileCard.editing ? "Show diff" : "Edit"
                            onClicked: ArtifactVM.setEditing(fileCard.index, !fileCard.editing)
                        }
                    }

                    DiffText {
                        visible: fileCard.included && !fileCard.editing
                        Layout.fillWidth: true
                        maximumHeight: 420
                        text: visible ? (fileCard.model.diffText || "No changes") : ""
                    }

                    Loader {
                        active: fileCard.editing && fileCard.included
                        visible: active
                        Layout.fillWidth: true
                        sourceComponent: ScrollView {
                            implicitHeight: Math.min(420, fileText.implicitHeight)
                            PanelTextArea {
                                id: fileText
                                text: fileCard.model.fields ? fileCard.model.fields.after : ""
                                font.family: Theme.fontMono
                                font.pixelSize: Theme.fontSizeXs
                                wrapMode: TextEdit.NoWrap
                                onTextEdited: ArtifactVM.editField(fileCard.index, "after", text)
                            }
                        }
                    }
                }
            }
        }

        // Email drafts
        ListView {
            objectName: "artifactEmails"
            visible: pane.kind === "emails"
            Layout.fillWidth: true
            Layout.fillHeight: true
            clip: true
            spacing: 8
            cacheBuffer: 1200
            boundsBehavior: Flickable.StopAtBounds
            model: pane.kind === "emails" ? ArtifactVM.items : null
            ScrollBar.vertical: ScrollBar { policy: ScrollBar.AsNeeded }

            delegate: Rectangle {
                id: emailCard
                required property int index
                required property var model
                readonly property var fields: model.fields || ({})
                readonly property bool included: Boolean(model.included)
                width: ListView.view.width
                height: emailCol.implicitHeight + 16
                radius: Theme.radiusSm
                color: Theme.bgElevated
                border.width: 1
                border.color: model.edited ? Qt.alpha(Theme.accent, 0.6) : Theme.borderSubtle

                ColumnLayout {
                    id: emailCol
                    anchors.left: parent.left
                    anchors.right: parent.right
                    anchors.top: parent.top
                    anchors.margins: 8
                    spacing: 6

                    RowLayout {
                        Layout.fillWidth: true
                        spacing: 8
                        PanelCheckBox {
                            on: emailCard.included
                            enabled: pane.canEdit
                            tooltipText: on ? "Leave this email out" : "Include this email"
                            onClicked: ArtifactVM.setIncluded(emailCard.index, !on)
                        }
                        Text {
                            textFormat: Text.PlainText
                            text: emailCard.included
                                  ? "Email " + (emailCard.index + 1)
                                  : (emailCard.fields.to || "") + " · " + (emailCard.fields.subject || "")
                            color: emailCard.included ? Theme.textSecondary : Theme.textMuted
                            font.family: Theme.fontSans
                            font.pixelSize: Theme.fontSizeXs
                            font.weight: Font.DemiBold
                            elide: Text.ElideRight
                            Layout.fillWidth: true
                        }
                        Text {
                            textFormat: Text.PlainText
                            visible: Boolean(emailCard.model.edited)
                            text: "edited"
                            color: Theme.accent
                            font.family: Theme.fontSans
                            font.pixelSize: Theme.fontSizeXs
                        }
                    }

                    Repeater {
                        model: [
                            { id: "to", label: "To" },
                            { id: "cc", label: "Cc" },
                            { id: "bcc", label: "Bcc" },
                            { id: "subject", label: "Subject" }
                        ]
                        delegate: RowLayout {
                            id: emailField
                            required property var modelData
                            visible: emailCard.included
                            Layout.fillWidth: true
                            spacing: 6
                            Text {
                                textFormat: Text.PlainText
                                text: emailField.modelData.label
                                color: Theme.textMuted
                                font.family: Theme.fontSans
                                font.pixelSize: Theme.fontSizeXs
                                Layout.preferredWidth: 46
                            }
                            PanelField {
                                text: emailCard.fields[emailField.modelData.id] || ""
                                readOnly: !pane.canEditText
                                topPadding: 4
                                bottomPadding: 4
                                Layout.fillWidth: true
                                onTextEdited: ArtifactVM.editField(emailCard.index, emailField.modelData.id, text)
                            }
                        }
                    }

                    PanelTextArea {
                        visible: emailCard.included
                        text: emailCard.fields.body || ""
                        readOnly: !pane.canEditText
                        Layout.fillWidth: true
                        onTextEdited: ArtifactVM.editField(emailCard.index, "body", text)
                    }
                }
            }
        }

        // Plan steps
        ListView {
            objectName: "artifactPlan"
            visible: pane.kind === "plan"
            Layout.fillWidth: true
            Layout.fillHeight: true
            clip: true
            spacing: 8
            cacheBuffer: 1200
            boundsBehavior: Flickable.StopAtBounds
            model: pane.kind === "plan" ? ArtifactVM.items : null
            ScrollBar.vertical: ScrollBar { policy: ScrollBar.AsNeeded }

            delegate: Rectangle {
                id: stepCard
                required property int index
                required property var model
                readonly property var fields: model.fields || ({})
                readonly property bool included: Boolean(model.included)
                width: ListView.view.width
                height: stepCol.implicitHeight + 16
                radius: Theme.radiusSm
                color: Theme.bgElevated
                border.width: 1
                border.color: model.edited ? Qt.alpha(Theme.accent, 0.6) : Theme.borderSubtle

                ColumnLayout {
                    id: stepCol
                    anchors.left: parent.left
                    anchors.right: parent.right
                    anchors.top: parent.top
                    anchors.margins: 8
                    spacing: 6

                    RowLayout {
                        Layout.fillWidth: true
                        spacing: 8
                        PanelCheckBox {
                            on: stepCard.included
                            enabled: pane.canEdit
                            tooltipText: on ? "Leave this step out" : "Include this step"
                            onClicked: ArtifactVM.setIncluded(stepCard.index, !on)
                        }
                        Text {
                            textFormat: Text.PlainText
                            text: (stepCard.index + 1) + ". " + (stepCard.fields.purpose || "")
                            color: stepCard.included ? Theme.textPrimary : Theme.textMuted
                            font.family: Theme.fontSans
                            font.pixelSize: Theme.fontSizeSm
                            wrapMode: Text.Wrap
                            Layout.fillWidth: true
                        }
                    }
                    Text {
                        textFormat: Text.PlainText
                        visible: stepCard.included
                        text: (stepCard.fields.tool || "").replace(/_/g, " ") + (stepCard.model.edited ? " · edited" : "")
                        color: Theme.textMuted
                        font.family: Theme.fontSans
                        font.pixelSize: Theme.fontSizeXs
                        Layout.fillWidth: true
                    }
                    PanelTextArea {
                        visible: stepCard.included
                        text: stepCard.fields.arguments || ""
                        readOnly: !pane.canEditText
                        Layout.fillWidth: true
                        onTextEdited: ArtifactVM.editField(stepCard.index, "arguments", text)
                    }
                }
            }
        }

        // CSV rows
        Flickable {
            id: sheet
            objectName: "artifactSheet"
            visible: pane.kind === "table"
            Layout.fillWidth: true
            Layout.fillHeight: true
            clip: true
            boundsBehavior: Flickable.StopAtBounds
            flickableDirection: Flickable.HorizontalFlick
            contentWidth: Math.max(width, columnsWidth + 46)
            contentHeight: height
            ScrollBar.horizontal: ScrollBar { policy: ScrollBar.AsNeeded }

            readonly property var columns: pane.current.columns || []
            readonly property int columnsWidth: {
                var total = 0
                for (var i = 0; i < columns.length; i++)
                    total += columns[i].width + 4
                return total
            }

            Row {
                id: sheetHeader
                height: 26
                spacing: 4
                Item {
                    width: 30
                    height: 26
                    PanelCheckBox {
                        anchors.centerIn: parent
                        on: ArtifactVM.allIncluded
                        enabled: pane.canEdit
                        tooltipText: on ? "Clear all rows" : "Select all rows"
                        onClicked: ArtifactVM.setAllIncluded(!on)
                    }
                }
                Repeater {
                    model: sheet.columns
                    delegate: Text {
                        textFormat: Text.PlainText
                        required property var modelData
                        width: modelData.width
                        height: 26
                        leftPadding: 6
                        verticalAlignment: Text.AlignVCenter
                        text: modelData.name
                        color: Theme.textSecondary
                        font.family: Theme.fontSans
                        font.pixelSize: Theme.fontSizeXs
                        font.weight: Font.DemiBold
                        elide: Text.ElideRight
                    }
                }
            }

            ListView {
                objectName: "artifactRows"
                y: sheetHeader.height
                width: sheet.contentWidth
                height: sheet.height - y - 10
                clip: true
                spacing: 2
                boundsBehavior: Flickable.StopAtBounds
                model: pane.kind === "table" ? ArtifactVM.items : null
                ScrollBar.vertical: ScrollBar { policy: ScrollBar.AsNeeded }

                delegate: Row {
                    id: sheetRow
                    required property int index
                    required property var model
                    readonly property var fields: model.fields || ({})
                    height: 28
                    spacing: 4

                    Item {
                        width: 30
                        height: 28
                        PanelCheckBox {
                            anchors.centerIn: parent
                            on: Boolean(sheetRow.model.included)
                            enabled: pane.canEdit
                            tooltipText: on ? "Leave this row out" : "Include this row"
                            onClicked: ArtifactVM.setIncluded(sheetRow.index, !on)
                        }
                    }
                    Repeater {
                        model: sheet.columns
                        delegate: PanelField {
                            required property var modelData
                            width: modelData.width
                            height: 28
                            opacity: sheetRow.model.included ? 1.0 : 0.4
                            font.pixelSize: Theme.fontSizeXs
                            text: sheetRow.fields[modelData.name] || ""
                            readOnly: !pane.canEditText
                            onTextEdited: ArtifactVM.editField(sheetRow.index, modelData.name, text)
                            // Show the start of a long value, not its end.
                            Component.onCompleted: cursorPosition = 0
                        }
                    }
                }
            }
        }

        RowLayout {
            Layout.fillWidth: true
            spacing: 8

            SmallButton {
                visible: Boolean(pane.current.isRequest) && pane.current.status === "pending"
                text: ArtifactVM.hasChanges ? "Approve with changes" : "Approve"
                tone: "primary"
                onClicked: ArtifactVM.approve()
            }
            SmallButton {
                visible: Boolean(pane.current.isRequest) && pane.current.status === "pending"
                text: "Reject"
                tone: "danger"
                onClicked: ArtifactVM.reject()
            }
            SmallButton {
                visible: !pane.current.isRequest && pane.canEdit && ArtifactVM.hasChanges
                text: "Save file"
                tone: "primary"
                onClicked: ArtifactVM.saveFile()
            }
            SmallButton {
                visible: pane.canEdit && ArtifactVM.hasChanges
                text: "Reset"
                onClicked: ArtifactVM.reset()
            }
            Text {
                textFormat: Text.PlainText
                text: WorkspaceVM.codeEditActive && pane.kind === "diff" && pane.current.status !== "pending"
                      ? WorkspaceVM.codeEditStage : ArtifactVM.selectionLabel
                color: Theme.textMuted
                font.family: Theme.fontSans
                font.pixelSize: Theme.fontSizeXs
                horizontalAlignment: Text.AlignRight
                elide: Text.ElideRight
                Layout.fillWidth: true
            }
        }
    }
}
