import QtQuick
import QtQuick.Controls.Basic
import QtQuick.Layouts
import Jarvis 1.0
import Jarvis.Bridge 1.0
import "../components"

Rectangle {
    id: drawer

    color: Theme.bgSidebar
    clip: true

    // Subtle left hairline
    Rectangle {
        anchors.top: parent.top
        anchors.bottom: parent.bottom
        anchors.left: parent.left
        width: 1
        color: Theme.borderSubtle
    }

    ColumnLayout {
        anchors.fill: parent
        anchors.margins: 12
        spacing: 10

        // Drawer header
        RowLayout {
            Layout.fillWidth: true
            spacing: 8

            Text {
                textFormat: Text.PlainText
                text: {
                    if (AppState.activeWorkspaceTab === "knowledge") return "Knowledge"
                    if (AppState.activeWorkspaceTab === "memory") return "Memory"
                    if (AppState.activeWorkspaceTab === "tasks") return "Tasks"
                    if (AppState.activeWorkspaceTab === "diffs") return "Diffs & Approvals"
                    return "Diagnostics"
                }
                color: Theme.textPrimary
                font.family: Theme.fontSans
                font.pixelSize: Theme.fontSizeTitle
                font.weight: Font.DemiBold
                Layout.fillWidth: true
                elide: Text.ElideRight
            }

            IconButton {
                iconName: "refresh"
                iconSize: 14
                buttonSize: 26
                tooltipText: "Refresh"
                onClicked: WorkspaceVM.refreshAll()
            }

            IconButton {
                iconName: "close"
                iconSize: 14
                buttonSize: 26
                tooltipText: "Close drawer"
                onClicked: AppState.setDrawerOpen(false)
            }
        }

        // ------------------------------------------------------------------
        // 1. KNOWLEDGE TAB
        // ------------------------------------------------------------------
        ColumnLayout {
            visible: AppState.activeWorkspaceTab === "knowledge"
            Layout.fillWidth: true
            Layout.fillHeight: true
            spacing: 8

            // Folder & relative sync timestamp bar
            Rectangle {
                Layout.fillWidth: true
                implicitHeight: 54
                radius: Theme.radiusSm
                color: Theme.bgElevated

                RowLayout {
                    anchors.fill: parent
                    anchors.margins: 10
                    spacing: 8

                    LucideIcon {
                        name: "folder"
                        size: 16
                        color: Theme.accent
                    }

                    ColumnLayout {
                        Layout.fillWidth: true
                        spacing: 2

                        Text {
                            textFormat: Text.PlainText
                            text: WorkspaceVM.knowledgeFolderName
                            color: Theme.textPrimary
                            font.family: Theme.fontSans
                            font.pixelSize: Theme.fontSizeSm
                            font.weight: Font.Medium
                            elide: Text.ElideRight
                            Layout.fillWidth: true

                            MouseArea {
                                id: folderHover
                                anchors.fill: parent
                                hoverEnabled: true
                            }
                            ToolTip.visible: folderHover.containsMouse && WorkspaceVM.knowledgeFolderFull.length > 0
                            ToolTip.text: WorkspaceVM.knowledgeFolderFull
                        }

                        Text {
                            textFormat: Text.PlainText
                            text: WorkspaceVM.knowledgeSyncLabel + " · " + WorkspaceVM.knowledgeDocCount + " docs"
                            color: Theme.textMuted
                            font.family: Theme.fontSans
                            font.pixelSize: Theme.fontSizeXs
                            elide: Text.ElideRight
                            Layout.fillWidth: true
                        }
                    }

                    IconButton {
                        iconName: "plus"
                        iconSize: 14
                        buttonSize: 26
                        tooltipText: "Add knowledge folder"
                        onClicked: WorkspaceVM.triggerSelectKnowledgeFolder()
                    }

                    IconButton {
                        iconName: "refresh"
                        iconSize: 14
                        buttonSize: 26
                        tooltipText: "Sync folders"
                        onClicked: WorkspaceVM.syncKnowledge()
                    }
                }
            }

            // Live fillable sync progress bar
            Rectangle {
                visible: WorkspaceVM.knowledgeSyncActive || WorkspaceVM.knowledgeSyncStage === "Done"
                Layout.fillWidth: true
                implicitHeight: 42
                radius: Theme.radiusSm
                color: Theme.bgElevated
                border.width: 1
                border.color: WorkspaceVM.knowledgeSyncActive ? Theme.borderSubtle : Theme.success

                ColumnLayout {
                    anchors.fill: parent
                    anchors.leftMargin: 10
                    anchors.rightMargin: 10
                    anchors.topMargin: 6
                    anchors.bottomMargin: 6
                    spacing: 5

                    RowLayout {
                        Layout.fillWidth: true
                        spacing: 6

                        Text {
                            textFormat: Text.PlainText
                            text: WorkspaceVM.knowledgeSyncActive
                                  ? (WorkspaceVM.knowledgeSyncStage || "Syncing…")
                                  : "Sync complete"
                            color: WorkspaceVM.knowledgeSyncActive ? Theme.textSecondary : Theme.success
                            font.family: Theme.fontSans
                            font.pixelSize: Theme.fontSizeXs
                            elide: Text.ElideMiddle
                            Layout.fillWidth: true
                        }

                        Text {
                            textFormat: Text.PlainText
                            text: Math.round(WorkspaceVM.knowledgeSyncProgress * 100) + "%"
                            color: WorkspaceVM.knowledgeSyncActive ? Theme.textMuted : Theme.success
                            font.family: Theme.fontMono
                            font.pixelSize: Theme.fontSizeXs
                        }

                        IconButton {
                            visible: WorkspaceVM.knowledgeSyncActive
                            iconName: "close"
                            iconSize: 10
                            buttonSize: 16
                            tooltipText: "Cancel sync"
                            onClicked: WorkspaceVM.cancelKnowledgeSync()
                        }
                    }

                    Rectangle {
                        id: syncProgressTrack
                        Layout.fillWidth: true
                        height: 6
                        radius: 3
                        color: Theme.bgCanvas
                        clip: true

                        Rectangle {
                            height: parent.height
                            width: Math.max(0, Math.min(parent.width, parent.width * WorkspaceVM.knowledgeSyncProgress))
                            radius: 3
                            color: WorkspaceVM.knowledgeSyncActive ? Theme.accent : Theme.success

                            Behavior on width {
                                NumberAnimation { duration: 140; easing.type: Easing.OutCubic }
                            }
                        }
                    }
                }
            }

            // Configured root folders (multi-folder chips with remove button)
            Flow {
                visible: WorkspaceVM.knowledgeRootCount > 0
                Layout.fillWidth: true
                spacing: 6

                Repeater {
                    model: WorkspaceVM.knowledgeRoots
                    delegate: Rectangle {
                        required property var modelData
                        height: 24
                        width: Math.min(parent.width, chipRow.implicitWidth + 14)
                        radius: Theme.radiusSm
                        color: Theme.bgElevated
                        border.width: 1
                        border.color: Theme.borderSubtle

                        MouseArea {
                            id: chipHover
                            anchors.fill: parent
                            hoverEnabled: true
                            acceptedButtons: Qt.NoButton
                        }

                        RowLayout {
                            id: chipRow
                            anchors.fill: parent
                            anchors.leftMargin: 7
                            anchors.rightMargin: 5
                            spacing: 4

                            LucideIcon {
                                name: "folder"
                                size: 11
                                color: Theme.accent
                            }

                            Text {
                                textFormat: Text.PlainText
                                text: modelData.label || ""
                                color: Theme.textPrimary
                                font.family: Theme.fontSans
                                font.pixelSize: Theme.fontSizeXs
                                elide: Text.ElideRight
                                Layout.maximumWidth: 160
                            }

                            IconButton {
                                iconName: "close"
                                iconSize: 10
                                buttonSize: 16
                                tooltipText: "Remove folder"
                                onClicked: {
                                    if (modelData.path) {
                                        WorkspaceVM.removeKnowledgeFolder(modelData.path)
                                    }
                                }
                            }
                        }

                        ToolTip.visible: chipHover.containsMouse && (modelData.path || "").length > 0
                        ToolTip.text: modelData.path || ""
                    }
                }
            }

            // Single clean segmented sub-view switcher (Docs | Search | Citation)
            Rectangle {
                Layout.fillWidth: true
                implicitHeight: 30
                radius: Theme.radiusSm
                color: Theme.bgCanvas
                border.width: 1
                border.color: Theme.borderSubtle

                RowLayout {
                    anchors.fill: parent
                    anchors.margins: 3
                    spacing: 2

                    Repeater {
                        model: [
                            { id: "docs", label: "Docs" },
                            { id: "search", label: "Search" },
                            { id: "citation", label: "Source" }
                        ]
                        delegate: AbstractButton {
                            id: subBtn
                            readonly property bool active: WorkspaceVM.knowledgeSubView === modelData.id
                            Layout.fillWidth: true
                            Layout.fillHeight: true
                            hoverEnabled: true
                            onClicked: WorkspaceVM.setKnowledgeSubView(modelData.id)

                            background: Rectangle {
                                radius: Theme.radiusSm - 2
                                color: subBtn.active ? Theme.bgElevated : (subBtn.hovered ? Theme.bgHover : "transparent")
                            }
                            contentItem: Text {
                                textFormat: Text.PlainText
                                text: modelData.label
                                color: subBtn.active ? Theme.textPrimary : Theme.textMuted
                                font.family: Theme.fontSans
                                font.pixelSize: Theme.fontSizeXs
                                font.weight: subBtn.active ? Font.DemiBold : Font.Normal
                                horizontalAlignment: Text.AlignHCenter
                                verticalAlignment: Text.AlignVCenter
                            }
                        }
                    }
                }
            }

            // Search input (for Search sub-view)
            Rectangle {
                visible: WorkspaceVM.knowledgeSubView === "search"
                Layout.fillWidth: true
                Layout.preferredHeight: 32
                radius: Theme.radiusSm
                color: Theme.bgElevated
                border.width: 1
                border.color: knSearch.activeFocus ? Theme.accent : Theme.borderSubtle

                RowLayout {
                    anchors.fill: parent
                    anchors.leftMargin: 8
                    anchors.rightMargin: 8
                    spacing: 6

                    LucideIcon { name: "search"; size: 13; color: Theme.textMuted }

                    TextInput {
                        id: knSearch
                        Layout.fillWidth: true
                        color: Theme.textPrimary
                        font.family: Theme.fontSans
                        font.pixelSize: Theme.fontSizeSm
                        clip: true
                        selectByMouse: true
                        onAccepted: WorkspaceVM.searchKnowledge(text)
                        onTextChanged: WorkspaceVM.scheduleKnowledgeSearch(text)

                        Text {
                            textFormat: Text.PlainText
                            visible: knSearch.text.length === 0
                            text: "Search indexed docs..."
                            color: Theme.textMuted
                            font.family: Theme.fontSans
                            font.pixelSize: Theme.fontSizeSm
                            anchors.verticalCenter: parent.verticalCenter
                        }
                    }
                }
            }

            // Docs List (organized by top-level folder)
            Item {
                visible: WorkspaceVM.knowledgeSubView === "docs"
                Layout.fillWidth: true
                Layout.fillHeight: true

                ListView {
                    anchors.fill: parent
                    clip: true
                    spacing: 4
                    model: WorkspaceVM.knowledgeTreeRows

                    delegate: Item {
                        required property var modelData
                        readonly property bool isFolder: modelData.kind === "folder"
                        width: ListView.view.width
                        height: isFolder ? 34 : 46

                        // Top-level folder header row
                        Rectangle {
                            visible: isFolder
                            anchors.fill: parent
                            radius: Theme.radiusSm
                            color: folderRowHover.containsMouse ? Theme.bgHover : Theme.bgCanvas
                            border.width: 1
                            border.color: Theme.borderSubtle

                            RowLayout {
                                anchors.fill: parent
                                anchors.leftMargin: 8
                                anchors.rightMargin: 8
                                spacing: 6

                                LucideIcon {
                                    name: (modelData.expanded === true) ? "chevron_down" : "chevron_right"
                                    size: 13
                                    color: Theme.textMuted
                                }

                                LucideIcon {
                                    name: "folder"
                                    size: 14
                                    color: (modelData.isRoot === true) ? Theme.textMuted : Theme.accent
                                }

                                Text {
                                    textFormat: Text.PlainText
                                    text: isFolder ? (modelData.name || "") : ""
                                    color: Theme.textPrimary
                                    font.family: Theme.fontSans
                                    font.pixelSize: Theme.fontSizeSm
                                    font.weight: Font.DemiBold
                                    elide: Text.ElideRight
                                    Layout.fillWidth: true
                                }

                                LucideIcon {
                                    visible: isFolder && (modelData.issueCount || 0) > 0
                                    name: "warning"
                                    size: 12
                                    color: Theme.warning
                                }

                                Text {
                                    textFormat: Text.PlainText
                                    text: isFolder
                                          ? ((modelData.docCount || 0) === 1
                                             ? "1 doc"
                                             : (modelData.docCount || 0) + " docs")
                                          : ""
                                    color: Theme.textMuted
                                    font.family: Theme.fontMono
                                    font.pixelSize: Theme.fontSizeXs
                                }
                            }

                            MouseArea {
                                id: folderRowHover
                                anchors.fill: parent
                                hoverEnabled: true
                                cursorShape: Qt.PointingHandCursor
                                onClicked: {
                                    if (isFolder && modelData.name) {
                                        WorkspaceVM.toggleKnowledgeFolder(modelData.name)
                                    }
                                }
                            }
                        }

                        // Indented document row under its top-level folder
                        Item {
                            visible: !isFolder
                            anchors.fill: parent

                            Rectangle {
                                anchors.left: parent.left
                                anchors.leftMargin: 8
                                anchors.top: parent.top
                                anchors.bottom: parent.bottom
                                width: 2
                                radius: 1
                                color: Theme.borderSubtle
                            }

                            Rectangle {
                                anchors.fill: parent
                                anchors.leftMargin: 16
                                radius: Theme.radiusSm
                                color: docHover.containsMouse ? Theme.bgHover : Theme.bgElevated

                                ColumnLayout {
                                    anchors.fill: parent
                                    anchors.margins: 7
                                    spacing: 2

                                    Text {
                                        textFormat: Text.PlainText
                                        text: !isFolder ? (modelData.displayPath || modelData.docPath || "") : ""
                                        color: Theme.textPrimary
                                        font.family: Theme.fontSans
                                        font.pixelSize: Theme.fontSizeSm
                                        elide: Text.ElideMiddle
                                        Layout.fillWidth: true
                                    }
                                    Text {
                                        textFormat: Text.PlainText
                                        readonly property string docFlag: !isFolder ? (modelData.flag || "ok") : "ok"
                                        readonly property int secCount: !isFolder ? (modelData.sectionCount || 0) : 0
                                        text: secCount + " sections · " + docFlag
                                        color: docFlag === "ok" ? Theme.textMuted : Theme.warning
                                        font.family: Theme.fontMono
                                        font.pixelSize: Theme.fontSizeXs
                                        elide: Text.ElideRight
                                        Layout.fillWidth: true
                                    }
                                }

                                MouseArea {
                                    id: docHover
                                    anchors.fill: parent
                                    hoverEnabled: true
                                    cursorShape: Qt.PointingHandCursor
                                    onClicked: {
                                        if (!isFolder && modelData.docPath) {
                                            WorkspaceVM.inspectCitation(modelData.docPath, modelData.docPath, "")
                                        }
                                    }
                                }

                                ToolTip.visible: docHover.containsMouse && !isFolder && (modelData.docPath || "").length > 0
                                ToolTip.text: !isFolder ? (modelData.docPath || "") : ""
                            }
                        }
                    }
                }

                Text {
                    textFormat: Text.PlainText
                    visible: WorkspaceVM.knowledgeTreeRows.length === 0
                    anchors.centerIn: parent
                    width: parent.width - 24
                    text: "No indexed documents yet.\nAdd a folder with docs or code files to index."
                    color: Theme.textMuted
                    font.family: Theme.fontSans
                    font.pixelSize: Theme.fontSizeXs
                    horizontalAlignment: Text.AlignHCenter
                    wrapMode: Text.WordWrap
                }
            }

            // Search Hits List
            ListView {
                visible: WorkspaceVM.knowledgeSubView === "search"
                Layout.fillWidth: true
                Layout.fillHeight: true
                clip: true
                spacing: 6
                model: WorkspaceVM.retrievalModel

                delegate: Rectangle {
                    width: ListView.view.width
                    height: hitCol.implicitHeight + 16
                    radius: Theme.radiusSm
                    color: hitHover.containsMouse ? Theme.bgHover : Theme.bgElevated

                    ColumnLayout {
                        id: hitCol
                        anchors.left: parent.left
                        anchors.right: parent.right
                        anchors.top: parent.top
                        anchors.margins: 8
                        spacing: 3

                        Text {
                            textFormat: Text.PlainText
                            text: model.heading
                            color: Theme.textPrimary
                            font.family: Theme.fontSans
                            font.pixelSize: Theme.fontSizeSm
                            font.weight: Font.Medium
                            elide: Text.ElideRight
                            Layout.fillWidth: true
                        }
                        Text {
                            textFormat: Text.PlainText
                            text: model.docPath + " · " + model.location
                            color: Theme.accent
                            font.family: Theme.fontMono
                            font.pixelSize: Theme.fontSizeXs
                            elide: Text.ElideMiddle
                            Layout.fillWidth: true
                        }
                        Text {
                            textFormat: Text.PlainText
                            text: model.snippet
                            color: Theme.textSecondary
                            font.family: Theme.fontSans
                            font.pixelSize: Theme.fontSizeXs
                            wrapMode: Text.Wrap
                            maximumLineCount: 3
                            elide: Text.ElideRight
                            Layout.fillWidth: true
                        }
                    }

                    MouseArea {
                        id: hitHover
                        anchors.fill: parent
                        hoverEnabled: true
                        cursorShape: Qt.PointingHandCursor
                        onClicked: WorkspaceVM.inspectCitation(model.heading, model.docPath, model.location)
                    }
                }
            }

            // Citation / Source Passage Viewer
            Rectangle {
                visible: WorkspaceVM.knowledgeSubView === "citation"
                Layout.fillWidth: true
                Layout.fillHeight: true
                radius: Theme.radiusSm
                color: Theme.bgElevated

                ColumnLayout {
                    anchors.fill: parent
                    anchors.margins: 10
                    spacing: 6

                    Text {
                        textFormat: Text.PlainText
                        text: WorkspaceVM.citationTitle || "Select a citation or document"
                        color: Theme.textPrimary
                        font.family: Theme.fontSans
                        font.pixelSize: Theme.fontSizeBody
                        font.weight: Font.DemiBold
                        wrapMode: Text.Wrap
                        Layout.fillWidth: true
                    }

                    Text {
                        textFormat: Text.PlainText
                        visible: WorkspaceVM.citationPath.length > 0
                        text: WorkspaceVM.citationPath + (WorkspaceVM.citationLocation ? (" · " + WorkspaceVM.citationLocation) : "")
                        color: Theme.accent
                        font.family: Theme.fontMono
                        font.pixelSize: Theme.fontSizeXs
                        wrapMode: Text.WrapAnywhere
                        Layout.fillWidth: true
                    }

                    Flickable {
                        Layout.fillWidth: true
                        Layout.fillHeight: true
                        contentWidth: width
                        contentHeight: citBody.implicitHeight
                        clip: true

                        TextEdit {
                            id: citBody
                            width: parent.width
                            readOnly: true
                            selectByMouse: true
                            text: WorkspaceVM.citationExcerpt
                            color: Theme.textSecondary
                            font.family: Theme.fontSans
                            font.pixelSize: Theme.fontSizeSm
                            wrapMode: TextEdit.Wrap
                        }
                    }
                }
            }
        }

        // ------------------------------------------------------------------
        // 2. MEMORY TAB
        // ------------------------------------------------------------------
        ColumnLayout {
            visible: AppState.activeWorkspaceTab === "memory"
            Layout.fillWidth: true
            Layout.fillHeight: true
            spacing: 8

            RowLayout {
                Layout.fillWidth: true
                spacing: 6

                Rectangle {
                    Layout.fillWidth: true
                    Layout.preferredHeight: 32
                    radius: Theme.radiusSm
                    color: Theme.bgElevated
                    border.width: 1
                    border.color: memSearch.activeFocus ? Theme.accent : Theme.borderSubtle

                    RowLayout {
                        anchors.fill: parent
                        anchors.leftMargin: 8
                        anchors.rightMargin: 8
                        spacing: 6
                        LucideIcon { name: "search"; size: 13; color: Theme.textMuted }
                        TextInput {
                            id: memSearch
                            Layout.fillWidth: true
                            color: Theme.textPrimary
                            font.family: Theme.fontSans
                            font.pixelSize: Theme.fontSizeSm
                            clip: true
                            onTextChanged: WorkspaceVM.setMemoryQuery(text)
                            Text {
                                textFormat: Text.PlainText
                                visible: memSearch.text.length === 0
                                text: "Filter memory..."
                                color: Theme.textMuted
                                font.family: Theme.fontSans
                                font.pixelSize: Theme.fontSizeSm
                                anchors.verticalCenter: parent.verticalCenter
                            }
                        }
                    }
                }

                PillBadge {
                    text: "Flagged"
                    tone: WorkspaceVM.memoryOnlyFlagged ? "warning" : "neutral"
                    clickable: true
                    onClicked: WorkspaceVM.setMemoryOnlyFlagged(!WorkspaceVM.memoryOnlyFlagged)
                }
            }

            // Add a fact, or change one picked from the list below
            SmallButton {
                visible: !memEditor.visible
                text: "Add a fact"
                onClicked: memEditor.start("", "")
            }

            Rectangle {
                id: memEditor
                property bool adding: true
                function start(key, value) {
                    adding = key.length === 0
                    memKey.text = key
                    memValue.text = value
                    visible = true
                    if (adding) memKey.forceActiveFocus()
                    else memValue.forceActiveFocus()
                }
                function save() {
                    if (WorkspaceVM.saveMemory(memKey.text, memValue.text)) visible = false
                }

                visible: false
                Layout.fillWidth: true
                implicitHeight: memEditCol.implicitHeight + 16
                radius: Theme.radiusSm
                color: Theme.bgElevated
                border.width: 1
                border.color: Theme.borderStrong

                ColumnLayout {
                    id: memEditCol
                    anchors.left: parent.left
                    anchors.right: parent.right
                    anchors.top: parent.top
                    anchors.margins: 8
                    spacing: 6

                    PanelField {
                        id: memKey
                        Layout.fillWidth: true
                        enabled: memEditor.adding
                        placeholderText: "Name, such as product.name"
                        maximumLength: 64
                        onAccepted: memValue.forceActiveFocus()
                    }
                    PanelField {
                        id: memValue
                        Layout.fillWidth: true
                        placeholderText: "What Jarvis should remember"
                        maximumLength: 500
                        onAccepted: memEditor.save()
                    }
                    RowLayout {
                        spacing: 6
                        SmallButton { text: "Save"; tone: "primary"; onClicked: memEditor.save() }
                        SmallButton { text: "Cancel"; onClicked: memEditor.visible = false }
                    }
                }
            }

            // Suggested facts wait here until approved; nothing enters a prompt before that.
            Text {
                textFormat: Text.PlainText
                visible: WorkspaceVM.memorySuggestionCount > 0
                text: "Suggested (" + WorkspaceVM.memorySuggestionCount + ") · nothing is saved until you approve it"
                color: Theme.textMuted
                font.family: Theme.fontSans
                font.pixelSize: Theme.fontSizeXs
                elide: Text.ElideRight
                Layout.fillWidth: true
            }

            ListView {
                id: suggestionList
                visible: WorkspaceVM.memorySuggestionCount > 0
                Layout.fillWidth: true
                Layout.preferredHeight: Math.min(contentHeight, 320)
                clip: true
                spacing: 6
                model: WorkspaceVM.memorySuggestions

                delegate: Rectangle {
                    id: suggestionCard
                    property bool editing: false
                    width: ListView.view.width
                    height: sugCol.implicitHeight + 16
                    radius: Theme.radiusSm
                    color: Theme.bgElevated
                    border.width: 1
                    border.color: Qt.alpha(Theme.warning, 0.5)

                    ColumnLayout {
                        id: sugCol
                        anchors.left: parent.left
                        anchors.right: parent.right
                        anchors.top: parent.top
                        anchors.margins: 8
                        spacing: 4

                        RowLayout {
                            Layout.fillWidth: true
                            Text {
                                textFormat: Text.PlainText
                                text: modelData.memKey
                                color: Theme.textPrimary
                                font.family: Theme.fontMono
                                font.pixelSize: Theme.fontSizeXs
                                font.weight: Font.DemiBold
                                elide: Text.ElideRight
                                Layout.fillWidth: true
                            }
                            PillBadge {
                                text: modelData.replacesValue.length > 0 ? "replaces" : "new"
                                tone: modelData.replacesValue.length > 0 ? "warning" : "accent"
                            }
                        }

                        Text {
                            textFormat: Text.PlainText
                            visible: modelData.replacesValue.length > 0
                            text: "− " + (modelData.replacesKey !== modelData.memKey ? modelData.replacesKey + ": " : "") + modelData.replacesValue
                            color: Theme.danger
                            font.family: Theme.fontSans
                            font.pixelSize: Theme.fontSizeSm
                            font.strikeout: true
                            wrapMode: Text.Wrap
                            Layout.fillWidth: true
                        }

                        Text {
                            textFormat: Text.PlainText
                            visible: (modelData.conflictsText || "").length > 0
                            text: "May contradict " + (modelData.conflictsText || "")
                            color: Theme.warning
                            font.family: Theme.fontSans
                            font.pixelSize: Theme.fontSizeSm
                            wrapMode: Text.Wrap
                            Layout.fillWidth: true
                        }

                        Text {
                            textFormat: Text.PlainText
                            visible: !suggestionCard.editing
                            text: (modelData.replacesValue.length > 0 ? "+ " : "") + modelData.memValue
                            color: modelData.replacesValue.length > 0 ? Theme.success : Theme.textSecondary
                            font.family: Theme.fontSans
                            font.pixelSize: Theme.fontSizeSm
                            wrapMode: Text.Wrap
                            Layout.fillWidth: true
                        }

                        TextField {
                            id: sugEdit
                            visible: suggestionCard.editing
                            Layout.fillWidth: true
                            text: modelData.memValue
                            maximumLength: 240
                            color: Theme.textPrimary
                            font.family: Theme.fontSans
                            font.pixelSize: Theme.fontSizeSm
                            selectByMouse: true
                            background: Rectangle {
                                radius: Theme.radiusSm
                                color: Theme.bgSidebar
                                border.width: 1
                                border.color: sugEdit.activeFocus ? Theme.accent : Theme.borderSubtle
                            }
                            onAccepted: WorkspaceVM.acceptMemorySuggestion(modelData.suggestionId, text)
                        }

                        Text {
                            textFormat: Text.PlainText
                            text: "From " + modelData.provenance + " · “" + modelData.quote + "”"
                            color: Theme.textMuted
                            font.family: Theme.fontSans
                            font.pixelSize: Theme.fontSizeXs
                            elide: Text.ElideRight
                            maximumLineCount: 2
                            wrapMode: Text.Wrap
                            Layout.fillWidth: true
                        }

                        RowLayout {
                            spacing: 6
                            Button {
                                text: "Approve"
                                onClicked: WorkspaceVM.acceptMemorySuggestion(
                                    modelData.suggestionId, suggestionCard.editing ? sugEdit.text : "")
                                background: Rectangle { radius: Theme.radiusSm; color: Theme.accent }
                                contentItem: Text {
                                    textFormat: Text.PlainText
                                    text: parent.text; color: Theme.textOnAccent
                                    font.family: Theme.fontSans; font.pixelSize: Theme.fontSizeXs; font.weight: Font.DemiBold
                                    leftPadding: 10; rightPadding: 10; topPadding: 4; bottomPadding: 4
                                }
                            }
                            Button {
                                text: suggestionCard.editing ? "Cancel edit" : "Edit"
                                onClicked: {
                                    suggestionCard.editing = !suggestionCard.editing
                                    sugEdit.text = modelData.memValue
                                    if (suggestionCard.editing) sugEdit.forceActiveFocus()
                                }
                                background: Rectangle { radius: Theme.radiusSm; color: "transparent"; border.width: 1; border.color: Theme.borderSubtle }
                                contentItem: Text {
                                    textFormat: Text.PlainText
                                    text: parent.text; color: Theme.textPrimary
                                    font.family: Theme.fontSans; font.pixelSize: Theme.fontSizeXs
                                    leftPadding: 10; rightPadding: 10; topPadding: 4; bottomPadding: 4
                                }
                            }
                            Button {
                                text: "Dismiss"
                                onClicked: WorkspaceVM.dismissMemorySuggestion(modelData.suggestionId)
                                background: Rectangle { radius: Theme.radiusSm; color: "transparent"; border.width: 1; border.color: Theme.borderSubtle }
                                contentItem: Text {
                                    textFormat: Text.PlainText
                                    text: parent.text; color: Theme.danger
                                    font.family: Theme.fontSans; font.pixelSize: Theme.fontSizeXs
                                    leftPadding: 10; rightPadding: 10; topPadding: 4; bottomPadding: 4
                                }
                            }
                        }
                    }
                }
            }

            ListView {
                Layout.fillWidth: true
                Layout.fillHeight: true
                clip: true
                spacing: 6
                model: WorkspaceVM.memoryModel

                delegate: Rectangle {
                    width: ListView.view.width
                    height: memCol.implicitHeight + 16
                    radius: Theme.radiusSm
                    color: Theme.bgElevated

                    ColumnLayout {
                        id: memCol
                        anchors.left: parent.left
                        anchors.right: parent.right
                        anchors.top: parent.top
                        anchors.margins: 8
                        spacing: 3

                        RowLayout {
                            Layout.fillWidth: true
                            Text {
                                textFormat: Text.PlainText
                                text: model.memKey
                                color: Theme.textPrimary
                                font.family: Theme.fontMono
                                font.pixelSize: Theme.fontSizeXs
                                font.weight: Font.DemiBold
                                elide: Text.ElideRight
                                Layout.fillWidth: true
                            }
                            PillBadge {
                                visible: model.flag !== "ok"
                                text: model.flag
                                tone: model.flag === "conflict" ? "danger" : "warning"
                            }
                            IconButton {
                                iconName: "edit"
                                iconSize: 12
                                buttonSize: 22
                                tooltipText: "Edit"
                                onClicked: memEditor.start(model.memKey, model.memValue)
                            }
                            IconButton {
                                iconName: "trash"
                                iconSize: 12
                                buttonSize: 22
                                tooltipText: "Forget"
                                onClicked: WorkspaceVM.forgetMemory(model.memKey)
                            }
                        }

                        Text {
                            textFormat: Text.PlainText
                            text: model.memValue
                            color: Theme.textSecondary
                            font.family: Theme.fontSans
                            font.pixelSize: Theme.fontSizeSm
                            wrapMode: Text.Wrap
                            Layout.fillWidth: true
                        }
                    }
                }
            }
        }

        // ------------------------------------------------------------------
        // 3. TASKS TAB
        // ------------------------------------------------------------------
        Text {
            textFormat: Text.PlainText
            visible: AppState.activeWorkspaceTab === "tasks" && WorkspaceVM.interruptedRuns.length > 0
            text: "Cut off when Jarvis last closed"
            color: Theme.textMuted
            font.family: Theme.fontSans
            font.pixelSize: Theme.fontSizeXs
            font.weight: Font.DemiBold
            Layout.fillWidth: true
        }

        ListView {
            visible: AppState.activeWorkspaceTab === "tasks" && count > 0
            Layout.fillWidth: true
            Layout.preferredHeight: Math.min(contentHeight, 260)
            clip: true
            spacing: 6
            model: WorkspaceVM.interruptedRuns

            delegate: Rectangle {
                width: ListView.view.width
                height: cutCol.implicitHeight + 16
                radius: Theme.radiusSm
                color: Theme.bgElevated
                border.width: 1
                border.color: Qt.alpha(Theme.warning, 0.5)

                ColumnLayout {
                    id: cutCol
                    anchors.left: parent.left
                    anchors.right: parent.right
                    anchors.top: parent.top
                    anchors.margins: 8
                    spacing: 4

                    Text {
                        textFormat: Text.PlainText
                        text: modelData.title
                        color: Theme.textPrimary
                        font.family: Theme.fontSans
                        font.pixelSize: Theme.fontSizeSm
                        elide: Text.ElideRight
                        Layout.fillWidth: true
                    }
                    Text {
                        textFormat: Text.PlainText
                        text: modelData.detail
                        color: Theme.textSecondary
                        font.family: Theme.fontSans
                        font.pixelSize: Theme.fontSizeXs
                        wrapMode: Text.Wrap
                        Layout.fillWidth: true
                    }
                    RowLayout {
                        spacing: 6
                        SmallButton {
                            visible: modelData.canResume
                            text: "Resume"
                            tone: "primary"
                            onClicked: WorkspaceVM.resumeInterruptedRun(modelData.runId)
                        }
                        SmallButton {
                            visible: modelData.taskId >= 0
                            text: "Open chat"
                            onClicked: ChatVM.openConversation(modelData.taskId)
                        }
                        SmallButton {
                            text: "Dismiss"
                            onClicked: WorkspaceVM.dismissInterruptedRun(modelData.runId)
                        }
                    }
                }
            }
        }

        ListView {
            visible: AppState.activeWorkspaceTab === "tasks"
            Layout.fillWidth: true
            Layout.fillHeight: true
            clip: true
            spacing: 6
            model: WorkspaceVM.tasks

            delegate: Rectangle {
                width: ListView.view.width
                height: 54
                radius: Theme.radiusSm
                color: taskMouse.containsMouse ? Theme.bgHover : Theme.bgElevated

                ColumnLayout {
                    anchors.fill: parent
                    anchors.margins: 8
                    spacing: 2

                    RowLayout {
                        Layout.fillWidth: true
                        Text {
                            textFormat: Text.PlainText
                            text: modelData.goal
                            color: Theme.textPrimary
                            font.family: Theme.fontSans
                            font.pixelSize: Theme.fontSizeSm
                            elide: Text.ElideRight
                            Layout.fillWidth: true
                        }
                        PillBadge {
                            text: modelData.status
                            tone: modelData.status === "completed" ? "success" : (modelData.status === "waiting" ? "warning" : "accent")
                        }
                    }

                    Text {
                        textFormat: Text.PlainText
                        text: "@" + modelData.role + " · #" + modelData.taskId
                        color: Theme.textMuted
                        font.family: Theme.fontMono
                        font.pixelSize: Theme.fontSizeXs
                    }
                }

                MouseArea {
                    id: taskMouse
                    anchors.fill: parent
                    hoverEnabled: true
                    cursorShape: Qt.PointingHandCursor
                    onClicked: ChatVM.openConversation(modelData.taskId)
                }
            }
        }

        // ------------------------------------------------------------------
        // 4. DIFFS & APPROVALS TAB
        // ------------------------------------------------------------------
        Rectangle {
            visible: AppState.activeWorkspaceTab === "diffs"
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

                TextArea {
                    id: codeGoal
                    Layout.fillWidth: true
                    enabled: !WorkspaceVM.codeEditActive
                    placeholderText: "Describe the change. You see the diff before any file is touched."
                    placeholderTextColor: Theme.textMuted
                    color: Theme.textPrimary
                    selectionColor: Theme.accentSoft
                    selectedTextColor: Theme.textPrimary
                    font.family: Theme.fontSans
                    font.pixelSize: Theme.fontSizeSm
                    wrapMode: TextEdit.Wrap
                    background: Rectangle {
                        radius: Theme.radiusSm
                        color: Theme.bgSidebar
                        border.width: 1
                        border.color: codeGoal.activeFocus ? Theme.accent : Theme.borderSubtle
                    }
                }

                RowLayout {
                    Layout.fillWidth: true
                    spacing: 8
                    SmallButton {
                        visible: !WorkspaceVM.codeEditActive
                        text: "Propose edits"
                        tone: "primary"
                        onClicked: WorkspaceVM.startCodeEdit(codeGoal.text)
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
                    maximumHeight: 220
                    text: WorkspaceVM.codeEditResult
                }
            }
        }

        ListView {
            visible: AppState.activeWorkspaceTab === "diffs"
            Layout.fillWidth: true
            Layout.fillHeight: true
            clip: true
            spacing: 8
            model: WorkspaceVM.approvals

            delegate: Rectangle {
                width: ListView.view.width
                height: appCol.implicitHeight + 16
                radius: Theme.radiusSm
                color: Theme.bgElevated
                border.width: 1
                border.color: modelData.status === "pending" ? Qt.alpha(Theme.warning, 0.5) : Theme.borderSubtle

                ColumnLayout {
                    id: appCol
                    anchors.left: parent.left
                    anchors.right: parent.right
                    anchors.top: parent.top
                    anchors.margins: 10
                    spacing: 6

                    RowLayout {
                        Layout.fillWidth: true
                        Text {
                            textFormat: Text.PlainText
                            text: modelData.title
                            color: Theme.textPrimary
                            font.family: Theme.fontSans
                            font.pixelSize: Theme.fontSizeSm
                            font.weight: Font.DemiBold
                            elide: Text.ElideRight
                            Layout.fillWidth: true
                        }
                        PillBadge {
                            text: modelData.status
                            tone: modelData.status === "pending" ? "warning" : (modelData.status === "approved" ? "success" : "danger")
                        }
                    }

                    DiffText {
                        visible: modelData.expanded && modelData.details.length > 0
                        Layout.fillWidth: true
                        text: modelData.details
                    }
                    PillBadge {
                        visible: modelData.details.length > 0
                        text: modelData.expanded ? "Hide details" : "Show details"
                        iconName: modelData.expanded ? "chevron_up" : "chevron_down"
                        clickable: true
                        onClicked: WorkspaceVM.toggleApprovalDetails(modelData.requestId)
                    }

                    RowLayout {
                        visible: modelData.status === "pending"
                        spacing: 6
                        Button {
                            text: "Approve"
                            onClicked: WorkspaceVM.approveRequest(modelData.requestId)
                            background: Rectangle { radius: Theme.radiusSm; color: Theme.accent }
                            contentItem: Text {
                                textFormat: Text.PlainText
                                text: parent.text; color: Theme.textOnAccent
                                font.family: Theme.fontSans; font.pixelSize: Theme.fontSizeXs; font.weight: Font.DemiBold
                                leftPadding: 10; rightPadding: 10; topPadding: 4; bottomPadding: 4
                            }
                        }
                        Button {
                            text: "Reject"
                            onClicked: WorkspaceVM.rejectRequest(modelData.requestId)
                            background: Rectangle { radius: Theme.radiusSm; color: "transparent"; border.width: 1; border.color: Theme.borderSubtle }
                            contentItem: Text {
                                textFormat: Text.PlainText
                                text: parent.text; color: Theme.danger
                                font.family: Theme.fontSans; font.pixelSize: Theme.fontSizeXs
                                leftPadding: 10; rightPadding: 10; topPadding: 4; bottomPadding: 4
                            }
                        }
                    }
                }
            }

            Text {
                textFormat: Text.PlainText
                visible: parent.count === 0
                anchors.centerIn: parent
                text: "No pending diffs or approvals"
                color: Theme.textMuted
                font.family: Theme.fontSans
                font.pixelSize: Theme.fontSizeSm
            }
        }

        // ------------------------------------------------------------------
        // 5. DIAGNOSTICS & MODELS TAB
        // ------------------------------------------------------------------
        Flickable {
            visible: AppState.activeWorkspaceTab === "diagnostics"
            Layout.fillWidth: true
            Layout.fillHeight: true
            contentWidth: width
            contentHeight: diagCol.implicitHeight + 12
            clip: true
            boundsBehavior: Flickable.StopAtBounds

            ScrollBar.vertical: ScrollBar { policy: ScrollBar.AsNeeded }

            ColumnLayout {
                id: diagCol
                width: parent.width
                spacing: 8

                // Active Model Switcher Section
                Text {
                    textFormat: Text.PlainText
                    visible: AppState.availableModels.length > 0
                    text: "Active Model"
                    color: Theme.textMuted
                    font.family: Theme.fontSans
                    font.pixelSize: Theme.fontSizeXs
                    font.weight: Font.DemiBold
                    Layout.fillWidth: true
                }

                Repeater {
                    model: AppState.availableModels
                    delegate: Rectangle {
                        Layout.fillWidth: true
                        implicitHeight: modelCardCol.implicitHeight + 16
                        radius: Theme.radiusSm
                        color: modelData.active
                               ? Theme.accentSoft
                               : (modelCardMouse.containsMouse ? Theme.bgHover : Theme.bgElevated)
                        border.width: 1
                        border.color: modelData.active
                                      ? Theme.accent
                                      : (modelData.pending ? Theme.warning : Theme.borderSubtle)

                        Behavior on color {
                            ColorAnimation { duration: Theme.animFast; easing.type: Easing.OutCubic }
                        }

                        ColumnLayout {
                            id: modelCardCol
                            anchors.left: parent.left
                            anchors.right: parent.right
                            anchors.top: parent.top
                            anchors.margins: 8
                            spacing: 3

                            RowLayout {
                                Layout.fillWidth: true
                                spacing: 6

                                Text {
                                    textFormat: Text.PlainText
                                    text: modelData.name
                                    color: Theme.textPrimary
                                    font.family: Theme.fontSans
                                    font.pixelSize: Theme.fontSizeSm
                                    font.weight: modelData.active ? Font.DemiBold : Font.Medium
                                    elide: Text.ElideRight
                                    Layout.fillWidth: true
                                }

                                PillBadge {
                                    visible: modelData.active
                                    text: "Active"
                                    tone: "accent"
                                }

                                PillBadge {
                                    visible: !modelData.active && modelData.pending
                                    text: "Queued"
                                    tone: "warning"
                                }
                            }

                            Text {
                                textFormat: Text.PlainText
                                text: modelData.architecture + " · " + modelData.contextLength + " tok"
                                      + (modelData.vision ? " · Vision" : "")
                                      + (modelData.thinking ? " · Thinking" : "")
                                color: Theme.textMuted
                                font.family: Theme.fontMono
                                font.pixelSize: Theme.fontSizeXs
                                elide: Text.ElideRight
                                Layout.fillWidth: true
                            }

                            Text {
                                textFormat: Text.PlainText
                                visible: modelData.fitLabel && modelData.fitLabel.length > 0
                                text: modelData.fitLabel
                                color: modelData.fitLevel === "warning" ? Theme.warning : Theme.textSecondary
                                font.family: Theme.fontSans
                                font.pixelSize: Theme.fontSizeXs
                                wrapMode: Text.Wrap
                                Layout.fillWidth: true
                            }
                        }

                        MouseArea {
                            id: modelCardMouse
                            anchors.fill: parent
                            hoverEnabled: true
                            cursorShape: Qt.PointingHandCursor
                            onClicked: AppState.selectModel(modelData.id)
                        }
                    }
                }

                Text {
                    textFormat: Text.PlainText
                    visible: AppState.activeModelTuning && AppState.activeModelTuning.modelId
                    text: "Performance & MoE Tuning"
                    color: Theme.textMuted
                    font.family: Theme.fontSans
                    font.pixelSize: Theme.fontSizeXs
                    font.weight: Font.DemiBold
                    Layout.topMargin: AppState.availableModels.length > 0 ? 6 : 0
                    Layout.fillWidth: true
                }

                ModelTuningCard {
                    Layout.fillWidth: true
                }

                Text {
                    textFormat: Text.PlainText
                    text: "Hardware & Runtime"
                    color: Theme.textMuted
                    font.family: Theme.fontSans
                    font.pixelSize: Theme.fontSizeXs
                    font.weight: Font.DemiBold
                    Layout.topMargin: 6
                    Layout.fillWidth: true
                }

                SmallButton {
                    text: "Save a report for bug reports"
                    onClicked: WorkspaceVM.requestDiagnosticsExport()
                }

                Repeater {
                    model: WorkspaceVM.diagnosticsRows
                    delegate: Rectangle {
                        Layout.fillWidth: true
                        implicitHeight: 36
                        radius: Theme.radiusSm
                        color: Theme.bgElevated

                        RowLayout {
                            anchors.fill: parent
                            anchors.leftMargin: 10
                            anchors.rightMargin: 10
                            Text {
                                textFormat: Text.PlainText
                                text: modelData.label
                                color: Theme.textMuted
                                font.family: Theme.fontSans
                                font.pixelSize: Theme.fontSizeXs
                                Layout.fillWidth: true
                            }
                            Text {
                                textFormat: Text.PlainText
                                text: modelData.value
                                color: Theme.textPrimary
                                font.family: Theme.fontMono
                                font.pixelSize: Theme.fontSizeXs
                                elide: Text.ElideRight
                            }
                        }
                    }
                }
            }
        }
    }
}
