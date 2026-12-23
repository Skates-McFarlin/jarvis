import QtQuick
import QtQuick.Controls.Basic
import QtQuick.Layouts
import Jarvis 1.0
import Jarvis.Bridge 1.0

Rectangle {
    id: card

    property var tuning: AppState.activeModelTuning
    property bool expandedAdvanced: false

    // Draft tuning state synced from AppState.activeModelTuning
    property string draftModelId: ""
    property string draftModelName: ""
    property bool draftIsMoe: false
    property int draftMoeLayers: 0
    property int draftMaxContextLimit: 32768
    property int draftMaxCpuThreads: 16
    property bool draftHasVision: false
    property bool draftSupportsThinking: false

    property int draftContextLength: 8192
    property int draftGpuLayers: 99
    property bool draftMoeCpuOffloadAll: false
    property int draftMoeCpuOffloadLayers: 0
    property string draftMoeOverrideMode: "flag"
    property string draftKvCacheK: "q8_0"
    property string draftKvCacheV: "q8_0"
    property string draftFlashAttn: "auto"
    property string draftMmprojPlacement: "disabled"
    property int draftBatchSize: 512
    property int draftUbatchSize: 512
    property int draftCpuThreads: 4
    property bool draftUseMmap: true
    property string draftLazyMode: "off"
    property string draftSpecType: "none"
    property int draftSpecDraftNMax: 2
    property bool draftThinkingEnabled: false

    // Live memory fit preview
    property string previewFitSummary: ""
    property string previewFitStatus: "ok"
    property string previewError: ""
    property bool isDirty: false

    function syncFromActive() {
        var t = AppState.activeModelTuning || {}
        if (!t.modelId) return
        draftModelId = t.modelId || ""
        draftModelName = t.modelName || ""
        draftIsMoe = !!t.isMoe
        draftMoeLayers = t.moeLayers || 0
        draftMaxContextLimit = t.maxContextLimit || 32768
        draftMaxCpuThreads = t.maxCpuThreads || 16
        draftHasVision = !!t.hasVision
        draftSupportsThinking = !!t.supportsThinking

        draftContextLength = t.contextLength || 8192
        draftGpuLayers = (t.gpuLayers !== undefined) ? t.gpuLayers : 99
        draftMoeCpuOffloadAll = !!t.moeCpuOffloadAll
        draftMoeCpuOffloadLayers = t.moeCpuOffloadLayers || 0
        draftMoeOverrideMode = t.moeOverrideMode || "flag"
        draftKvCacheK = t.kvCacheK || "q8_0"
        draftKvCacheV = t.kvCacheV || "q8_0"
        draftFlashAttn = t.flashAttn || "auto"
        draftMmprojPlacement = t.mmprojPlacement || "disabled"
        draftBatchSize = t.batchSize || 512
        draftUbatchSize = t.ubatchSize || 512
        draftCpuThreads = t.cpuThreads || 4
        draftUseMmap = (t.useMmap !== undefined) ? !!t.useMmap : true
        draftLazyMode = t.lazyMode || "off"
        draftSpecType = t.specType || "none"
        draftSpecDraftNMax = t.specDraftNMax || 2
        draftThinkingEnabled = !!t.thinkingEnabled

        previewFitSummary = t.fitSummary || ""
        previewFitStatus = t.fitStatus || "ok"
        previewError = ""
        isDirty = false
    }

    function buildDraftMap() {
        return {
            modelId: draftModelId,
            contextLength: draftContextLength,
            gpuLayers: draftGpuLayers,
            moeCpuOffloadAll: draftMoeCpuOffloadAll,
            moeCpuOffloadLayers: draftMoeCpuOffloadLayers,
            moeOverrideMode: draftMoeOverrideMode,
            kvCacheK: draftKvCacheK,
            kvCacheV: draftKvCacheV,
            flashAttn: draftFlashAttn,
            mmprojPlacement: draftMmprojPlacement,
            batchSize: draftBatchSize,
            ubatchSize: Math.min(draftBatchSize, draftUbatchSize),
            cpuThreads: draftCpuThreads,
            useMmap: draftUseMmap,
            lazyMode: draftUseMmap ? draftLazyMode : "off",
            specType: draftSpecType,
            specDraftNMax: draftSpecDraftNMax,
            thinkingEnabled: draftThinkingEnabled
        }
    }

    function updatePreview() {
        isDirty = true
        var res = AppState.previewModelTuning(buildDraftMap())
        if (res) {
            previewFitSummary = res.fitSummary || ""
            previewFitStatus = res.fitStatus || "ok"
            previewError = res.error || ""
        }
    }

    Component.onCompleted: syncFromActive()

    Connections {
        target: AppState
        function onActiveModelTuningChanged() {
            card.syncFromActive()
        }
    }

    visible: draftModelId.length > 0
    implicitHeight: contentCol.implicitHeight + 20
    radius: Theme.radiusSm
    color: Theme.bgElevated
    border.width: 1
    border.color: isDirty ? Theme.accent : Theme.borderSubtle

    // Reusable compact option chip row
    component OptionChip: Rectangle {
        property string label: ""
        property bool selected: false
        property bool enabledChip: true
        signal clicked()

        implicitHeight: 24
        implicitWidth: Math.max(38, chipText.implicitWidth + 14)
        radius: Theme.radiusSm
        opacity: enabledChip ? 1.0 : 0.45
        color: selected
               ? Theme.accentSoft
               : (chipMouse.containsMouse && enabledChip ? Theme.bgHover : Theme.bgSidebar)
        border.width: 1
        border.color: selected ? Theme.accent : Theme.borderSubtle

        Text {
            textFormat: Text.PlainText
            id: chipText
            anchors.centerIn: parent
            text: parent.label
            color: parent.selected ? Theme.accent : Theme.textPrimary
            font.family: Theme.fontMono
            font.pixelSize: Theme.fontSizeXs
            font.weight: parent.selected ? Font.DemiBold : Font.Normal
        }

        MouseArea {
            id: chipMouse
            anchors.fill: parent
            enabled: parent.enabledChip
            hoverEnabled: true
            cursorShape: enabled ? Qt.PointingHandCursor : Qt.ArrowCursor
            onClicked: parent.clicked()
        }
    }

    ColumnLayout {
        id: contentCol
        anchors.left: parent.left
        anchors.right: parent.right
        anchors.top: parent.top
        anchors.margins: 10
        spacing: 10

        // Header
        RowLayout {
            Layout.fillWidth: true
            spacing: 6

            Text {
                textFormat: Text.PlainText
                text: card.draftModelName
                color: Theme.textPrimary
                font.family: Theme.fontSans
                font.pixelSize: Theme.fontSizeSm
                font.weight: Font.DemiBold
                elide: Text.ElideRight
                Layout.fillWidth: true
            }

            PillBadge {
                text: AppState.harnessTierLabel
                tone: AppState.harnessTier === "expanded" ? "accent" : "neutral"
            }

            PillBadge {
                text: card.draftIsMoe ? "MoE" : "Dense"
                tone: card.draftIsMoe ? "accent" : "neutral"
            }
        }

        // 0. Harness Tier one-click selector (Auto / Compact / Expanded — applies immediately)
        RowLayout {
            Layout.fillWidth: true
            spacing: 5

            Text {
                textFormat: Text.PlainText
                text: "Harness Tier"
                color: Theme.textSecondary
                font.family: Theme.fontSans
                font.pixelSize: Theme.fontSizeXs
                Layout.fillWidth: true
            }

            Repeater {
                model: [
                    { id: "auto", label: "Auto" },
                    { id: "compact", label: "Compact" },
                    { id: "expanded", label: "Expanded" }
                ]
                delegate: OptionChip {
                    label: modelData.label
                    selected: AppState.harnessOverride === modelData.id
                    onClicked: AppState.setHarnessOverride(modelData.id)
                }
            }
        }

        // 0b. Thinking Mode immediate toggle (no server reload)
        RowLayout {
            visible: card.draftSupportsThinking
            Layout.fillWidth: true
            spacing: 5

            Text {
                textFormat: Text.PlainText
                text: "Thinking"
                color: Theme.textSecondary
                font.family: Theme.fontSans
                font.pixelSize: Theme.fontSizeXs
                Layout.fillWidth: true
            }

            OptionChip {
                label: "On"
                selected: AppState.thinkingEnabled
                onClicked: AppState.setThinkingEnabled(true)
            }

            OptionChip {
                label: "Off"
                selected: !AppState.thinkingEnabled
                onClicked: AppState.setThinkingEnabled(false)
            }
        }

        // 1. Context Window
        ColumnLayout {
            Layout.fillWidth: true
            spacing: 4

            RowLayout {
                Layout.fillWidth: true
                Text {
                    textFormat: Text.PlainText
                    text: "Context Window"
                    color: Theme.textSecondary
                    font.family: Theme.fontSans
                    font.pixelSize: Theme.fontSizeXs
                    Layout.fillWidth: true
                }
                Text {
                    textFormat: Text.PlainText
                    text: card.draftContextLength + " tok"
                    color: Theme.textPrimary
                    font.family: Theme.fontMono
                    font.pixelSize: Theme.fontSizeXs
                }
            }

            Flow {
                Layout.fillWidth: true
                spacing: 5

                Repeater {
                    model: [4096, 8192, 16384, 32768, 65536]
                    delegate: OptionChip {
                        visible: modelData <= card.draftMaxContextLimit
                        label: (modelData / 1024) + "K"
                        selected: card.draftContextLength === modelData
                        onClicked: {
                            card.draftContextLength = modelData
                            card.updatePreview()
                        }
                    }
                }
            }
        }

        // 2. GPU Layers (-ngl)
        ColumnLayout {
            Layout.fillWidth: true
            spacing: 3

            RowLayout {
                Layout.fillWidth: true
                Text {
                    textFormat: Text.PlainText
                    text: "GPU Layers (-ngl)"
                    color: Theme.textSecondary
                    font.family: Theme.fontSans
                    font.pixelSize: Theme.fontSizeXs
                    Layout.fillWidth: true
                }
                Text {
                    textFormat: Text.PlainText
                    text: card.draftGpuLayers >= 99 ? "All (99)" : (card.draftGpuLayers === 0 ? "CPU only (0)" : String(card.draftGpuLayers))
                    color: Theme.textPrimary
                    font.family: Theme.fontMono
                    font.pixelSize: Theme.fontSizeXs
                }
            }

            Slider {
                id: gpuSlider
                Layout.fillWidth: true
                from: 0
                to: 99
                stepSize: 1
                value: card.draftGpuLayers
                onMoved: {
                    card.draftGpuLayers = Math.round(value)
                    card.updatePreview()
                }
            }
        }

        // 3. MoE GPU/CPU Split (MoE models only)
        Rectangle {
            visible: card.draftIsMoe
            Layout.fillWidth: true
            implicitHeight: moeCol.implicitHeight + 14
            radius: Theme.radiusSm
            color: Theme.bgSidebar
            border.width: 1
            border.color: Theme.borderSubtle

            ColumnLayout {
                id: moeCol
                anchors.left: parent.left
                anchors.right: parent.right
                anchors.top: parent.top
                anchors.margins: 7
                spacing: 7

                RowLayout {
                    Layout.fillWidth: true
                    Text {
                        textFormat: Text.PlainText
                        text: "MoE GPU / CPU Split"
                        color: Theme.accent
                        font.family: Theme.fontSans
                        font.pixelSize: Theme.fontSizeXs
                        font.weight: Font.DemiBold
                        Layout.fillWidth: true
                    }
                    Text {
                        textFormat: Text.PlainText
                        text: card.draftMoeCpuOffloadAll
                              ? "All experts → CPU"
                              : (card.draftMoeCpuOffloadLayers > 0
                                 ? (card.draftMoeCpuOffloadLayers + "/" + card.draftMoeLayers + " CPU")
                                 : "All experts → GPU")
                        color: Theme.textPrimary
                        font.family: Theme.fontMono
                        font.pixelSize: Theme.fontSizeXs
                    }
                }

                // Offload all experts toggle
                RowLayout {
                    Layout.fillWidth: true
                    spacing: 6

                    Text {
                        textFormat: Text.PlainText
                        text: "All routed experts on CPU (--cpu-moe)"
                        color: Theme.textSecondary
                        font.family: Theme.fontSans
                        font.pixelSize: Theme.fontSizeXs
                        Layout.fillWidth: true
                        elide: Text.ElideRight
                    }

                    OptionChip {
                        label: card.draftMoeCpuOffloadAll ? "On" : "Off"
                        selected: card.draftMoeCpuOffloadAll
                        onClicked: {
                            card.draftMoeCpuOffloadAll = !card.draftMoeCpuOffloadAll
                            card.updatePreview()
                        }
                    }
                }

                // Partial CPU MoE layer split slider
                ColumnLayout {
                    Layout.fillWidth: true
                    spacing: 2
                    enabled: !card.draftMoeCpuOffloadAll && card.draftGpuLayers > 0
                    opacity: enabled ? 1.0 : 0.45

                    RowLayout {
                        Layout.fillWidth: true
                        Text {
                            textFormat: Text.PlainText
                            text: "CPU Expert Layers (--n-cpu-moe)"
                            color: Theme.textSecondary
                            font.family: Theme.fontSans
                            font.pixelSize: Theme.fontSizeXs
                            Layout.fillWidth: true
                        }
                        Text {
                            textFormat: Text.PlainText
                            text: card.draftMoeCpuOffloadLayers + " CPU / " + Math.max(0, card.draftMoeLayers - card.draftMoeCpuOffloadLayers) + " GPU"
                            color: Theme.textPrimary
                            font.family: Theme.fontMono
                            font.pixelSize: Theme.fontSizeXs
                        }
                    }

                    Slider {
                        Layout.fillWidth: true
                        from: 0
                        to: Math.max(1, card.draftMoeLayers)
                        stepSize: 1
                        value: card.draftMoeCpuOffloadLayers
                        onMoved: {
                            card.draftMoeCpuOffloadLayers = Math.round(value)
                            card.updatePreview()
                        }
                    }
                }

                // Override mode
                RowLayout {
                    Layout.fillWidth: true
                    spacing: 5
                    Text {
                        textFormat: Text.PlainText
                        text: "Offload Flag"
                        color: Theme.textSecondary
                        font.family: Theme.fontSans
                        font.pixelSize: Theme.fontSizeXs
                        Layout.fillWidth: true
                    }
                    OptionChip {
                        label: "--cpu-moe"
                        selected: card.draftMoeOverrideMode === "flag"
                        onClicked: {
                            card.draftMoeOverrideMode = "flag"
                            card.updatePreview()
                        }
                    }
                    OptionChip {
                        label: "-ot regex"
                        selected: card.draftMoeOverrideMode === "ot"
                        onClicked: {
                            card.draftMoeOverrideMode = "ot"
                            card.updatePreview()
                        }
                    }
                }
            }
        }

        // 4. KV Cache Quantization & Flash Attention
        RowLayout {
            Layout.fillWidth: true
            spacing: 6
            Text {
                textFormat: Text.PlainText
                text: "KV Cache (K/V)"
                color: Theme.textSecondary
                font.family: Theme.fontSans
                font.pixelSize: Theme.fontSizeXs
                Layout.fillWidth: true
            }
            Repeater {
                model: ["f16", "q8_0", "q4_0"]
                delegate: OptionChip {
                    label: modelData
                    selected: card.draftKvCacheK === modelData && card.draftKvCacheV === modelData
                    onClicked: {
                        card.draftKvCacheK = modelData
                        card.draftKvCacheV = modelData
                        card.updatePreview()
                    }
                }
            }
        }

        RowLayout {
            Layout.fillWidth: true
            spacing: 6
            Text {
                textFormat: Text.PlainText
                text: "Flash Attention"
                color: Theme.textSecondary
                font.family: Theme.fontSans
                font.pixelSize: Theme.fontSizeXs
                Layout.fillWidth: true
            }
            Repeater {
                model: ["auto", "on", "off"]
                delegate: OptionChip {
                    label: modelData
                    selected: card.draftFlashAttn === modelData
                    onClicked: {
                        card.draftFlashAttn = modelData
                        card.updatePreview()
                    }
                }
            }
        }

        // 5. CPU Threads
        ColumnLayout {
            Layout.fillWidth: true
            spacing: 2

            RowLayout {
                Layout.fillWidth: true
                Text {
                    textFormat: Text.PlainText
                    text: "CPU Threads"
                    color: Theme.textSecondary
                    font.family: Theme.fontSans
                    font.pixelSize: Theme.fontSizeXs
                    Layout.fillWidth: true
                }
                Text {
                    textFormat: Text.PlainText
                    text: card.draftCpuThreads + " / " + card.draftMaxCpuThreads
                    color: Theme.textPrimary
                    font.family: Theme.fontMono
                    font.pixelSize: Theme.fontSizeXs
                }
            }

            Slider {
                Layout.fillWidth: true
                from: 1
                to: Math.max(1, card.draftMaxCpuThreads)
                stepSize: 1
                value: card.draftCpuThreads
                onMoved: {
                    card.draftCpuThreads = Math.round(value)
                    card.updatePreview()
                }
            }
        }

        // 6. Collapsible Advanced Options (Batch, mmproj, mmap)
        Rectangle {
            Layout.fillWidth: true
            implicitHeight: 24
            radius: Theme.radiusSm
            color: advToggleMouse.containsMouse ? Theme.bgHover : "transparent"

            RowLayout {
                anchors.fill: parent
                anchors.leftMargin: 2
                anchors.rightMargin: 2
                Text {
                    textFormat: Text.PlainText
                    text: (card.expandedAdvanced ? "▾ " : "▸ ") + "Advanced (Batch, Vision, mmap, MTP)"
                    color: Theme.textMuted
                    font.family: Theme.fontSans
                    font.pixelSize: Theme.fontSizeXs
                    Layout.fillWidth: true
                }
            }

            MouseArea {
                id: advToggleMouse
                anchors.fill: parent
                hoverEnabled: true
                cursorShape: Qt.PointingHandCursor
                onClicked: card.expandedAdvanced = !card.expandedAdvanced
            }
        }

        ColumnLayout {
            visible: card.expandedAdvanced
            Layout.fillWidth: true
            spacing: 7

            RowLayout {
                visible: card.draftHasVision
                Layout.fillWidth: true
                spacing: 4
                Text {
                    textFormat: Text.PlainText
                    text: "Vision mmproj"
                    color: Theme.textSecondary
                    font.family: Theme.fontSans
                    font.pixelSize: Theme.fontSizeXs
                    Layout.fillWidth: true
                }
                Repeater {
                    model: ["gpu", "cpu", "ondemand", "disabled"]
                    delegate: OptionChip {
                        label: modelData
                        selected: card.draftMmprojPlacement === modelData
                        onClicked: {
                            card.draftMmprojPlacement = modelData
                            card.updatePreview()
                        }
                    }
                }
            }

            RowLayout {
                Layout.fillWidth: true
                spacing: 4
                Text {
                    textFormat: Text.PlainText
                    text: "Batch"
                    color: Theme.textSecondary
                    font.family: Theme.fontSans
                    font.pixelSize: Theme.fontSizeXs
                    Layout.fillWidth: true
                }
                Repeater {
                    model: [256, 512, 1024, 2048]
                    delegate: OptionChip {
                        label: String(modelData)
                        selected: card.draftBatchSize === modelData
                        onClicked: {
                            card.draftBatchSize = modelData
                            if (card.draftUbatchSize > modelData) {
                                card.draftUbatchSize = modelData
                            }
                            card.updatePreview()
                        }
                    }
                }
            }

            RowLayout {
                Layout.fillWidth: true
                spacing: 4
                Text {
                    textFormat: Text.PlainText
                    text: "Micro-batch"
                    color: Theme.textSecondary
                    font.family: Theme.fontSans
                    font.pixelSize: Theme.fontSizeXs
                    Layout.fillWidth: true
                }
                Repeater {
                    model: [128, 256, 512, 1024]
                    delegate: OptionChip {
                        visible: modelData <= card.draftBatchSize
                        label: String(modelData)
                        selected: card.draftUbatchSize === modelData
                        onClicked: {
                            card.draftUbatchSize = modelData
                            card.updatePreview()
                        }
                    }
                }
            }

            RowLayout {
                Layout.fillWidth: true
                spacing: 6
                Text {
                    textFormat: Text.PlainText
                    text: "Memory Mapping (mmap)"
                    color: Theme.textSecondary
                    font.family: Theme.fontSans
                    font.pixelSize: Theme.fontSizeXs
                    Layout.fillWidth: true
                }
                OptionChip {
                    label: card.draftUseMmap ? "On" : "Off"
                    selected: card.draftUseMmap
                    onClicked: {
                        card.draftUseMmap = !card.draftUseMmap
                        if (!card.draftUseMmap) {
                            card.draftLazyMode = "off"
                        }
                        card.updatePreview()
                    }
                }
            }

            RowLayout {
                Layout.fillWidth: true
                spacing: 6
                Text {
                    textFormat: Text.PlainText
                    text: "Lazy SSD Streaming (--lazy-mode)"
                    color: Theme.textSecondary
                    font.family: Theme.fontSans
                    font.pixelSize: Theme.fontSizeXs
                    Layout.fillWidth: true
                }
                OptionChip {
                    label: card.draftLazyMode === "on" ? "On" : "Off"
                    selected: card.draftLazyMode === "on"
                    enabledChip: card.draftUseMmap
                    onClicked: {
                        card.draftLazyMode = (card.draftLazyMode === "on") ? "off" : "on"
                        card.updatePreview()
                    }
                }
            }

            RowLayout {
                Layout.fillWidth: true
                spacing: 4
                Text {
                    textFormat: Text.PlainText
                    text: "Speculative Decoding"
                    color: Theme.textSecondary
                    font.family: Theme.fontSans
                    font.pixelSize: Theme.fontSizeXs
                    Layout.fillWidth: true
                }
                OptionChip {
                    label: "Off"
                    selected: card.draftSpecType !== "draft-mtp"
                    onClicked: {
                        card.draftSpecType = "none"
                        card.updatePreview()
                    }
                }
                OptionChip {
                    label: "MTP"
                    selected: card.draftSpecType === "draft-mtp"
                    onClicked: {
                        card.draftSpecType = "draft-mtp"
                        card.updatePreview()
                    }
                }
            }

            RowLayout {
                visible: card.draftSpecType === "draft-mtp"
                Layout.fillWidth: true
                spacing: 4
                Text {
                    textFormat: Text.PlainText
                    text: "MTP Draft Tokens"
                    color: Theme.textSecondary
                    font.family: Theme.fontSans
                    font.pixelSize: Theme.fontSizeXs
                    Layout.fillWidth: true
                }
                Repeater {
                    model: [1, 2, 3, 4]
                    delegate: OptionChip {
                        label: String(modelData)
                        selected: card.draftSpecDraftNMax === modelData
                        onClicked: {
                            card.draftSpecDraftNMax = modelData
                            card.updatePreview()
                        }
                    }
                }
            }
        }

        // 7. Live Memory Fit Estimate / Validation Error
        Rectangle {
            visible: card.previewError.length > 0 || card.previewFitSummary.length > 0
            Layout.fillWidth: true
            implicitHeight: fitText.implicitHeight + 12
            radius: Theme.radiusSm
            // "oom_risk" loads are refused by the switcher, so they show as errors here.
            readonly property bool danger: card.previewError.length > 0
                                           || card.previewFitStatus === "error"
                                           || card.previewFitStatus === "oom_risk"
            color: danger
                   ? Theme.dangerSoft
                   : (card.previewFitStatus === "warning" ? Theme.warningSoft : Theme.bgSidebar)
            border.width: 1
            border.color: danger
                          ? Theme.danger
                          : (card.previewFitStatus === "warning" ? Theme.warning : Theme.borderSubtle)

            Text {
                textFormat: Text.PlainText
                id: fitText
                anchors.left: parent.left
                anchors.right: parent.right
                anchors.top: parent.top
                anchors.margins: 6
                text: card.previewError.length > 0
                      ? card.previewError
                      : (card.previewFitStatus === "oom_risk"
                         ? card.previewFitSummary + " · Too large to load"
                         : card.previewFitSummary)
                color: parent.danger
                       ? Theme.danger
                       : (card.previewFitStatus === "warning" ? Theme.warning : Theme.textSecondary)
                font.family: Theme.fontMono
                font.pixelSize: Theme.fontSizeXs
                wrapMode: Text.Wrap
            }
        }

        // 8. Apply & Reload / Reset Defaults buttons
        RowLayout {
            Layout.fillWidth: true
            spacing: 6

            Rectangle {
                Layout.fillWidth: true
                implicitHeight: 30
                radius: Theme.radiusSm
                opacity: card.previewError.length === 0 ? 1.0 : 0.45
                color: applyMouse.containsMouse ? Theme.accentHover : Theme.accent

                Text {
                    textFormat: Text.PlainText
                    anchors.centerIn: parent
                    text: "Apply & Reload"
                    color: Theme.textOnAccent
                    font.family: Theme.fontSans
                    font.pixelSize: Theme.fontSizeXs
                    font.weight: Font.DemiBold
                }

                MouseArea {
                    id: applyMouse
                    anchors.fill: parent
                    enabled: card.previewError.length === 0
                    hoverEnabled: true
                    cursorShape: enabled ? Qt.PointingHandCursor : Qt.ArrowCursor
                    onClicked: AppState.applyModelTuning(card.buildDraftMap())
                }
            }

            Rectangle {
                implicitWidth: resetText.implicitWidth + 18
                implicitHeight: 30
                radius: Theme.radiusSm
                color: resetMouse.containsMouse ? Theme.bgHover : Theme.bgSidebar
                border.width: 1
                border.color: Theme.borderSubtle

                Text {
                    textFormat: Text.PlainText
                    id: resetText
                    anchors.centerIn: parent
                    text: "Reset"
                    color: Theme.textPrimary
                    font.family: Theme.fontSans
                    font.pixelSize: Theme.fontSizeXs
                }

                MouseArea {
                    id: resetMouse
                    anchors.fill: parent
                    hoverEnabled: true
                    cursorShape: Qt.PointingHandCursor
                    onClicked: AppState.resetModelTuning(card.draftModelId)
                }
            }
        }
    }
}
