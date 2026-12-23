import QtQuick
import QtQuick.Layouts
import Jarvis 1.0
import Jarvis.Bridge 1.0

// Controls of the coding agent, above the message box while Code mode is on.
Flow {
    id: strip

    spacing: 6

    PillBadge {
        objectName: "codeFolderPill"
        text: WorkspaceVM.codeFolderName || "Choose folder"
        iconName: "folder"
        tone: WorkspaceVM.codeFolderName ? "neutral" : "warning"
        clickable: !CodingVM.running
        tooltipText: WorkspaceVM.codeFolder || "Choose the project folder"
        onClicked: CodingVM.chooseFolder()
    }

    Row {
        spacing: 2
        Repeater {
            model: [
                { id: "plan", label: "Plan", tip: "Only reads, then tells you what it would change" },
                { id: "ask", label: "Ask", tip: "Asks before every edit and command" },
                { id: "auto_edit", label: "Auto-edit", tip: "Edits files at once. You can undo each edit" }
            ]
            delegate: PillBadge {
                required property var modelData
                objectName: "codeMode_" + modelData.id
                text: modelData.label
                tone: CodingVM.permissionMode === modelData.id ? "accent" : "neutral"
                clickable: !CodingVM.running
                tooltipText: modelData.tip
                onClicked: CodingVM.setPermissionMode(modelData.id)
            }
        }
    }

    PillBadge {
        text: WorkspaceVM.chromeDevConnected ? "● Chrome live" : "○ Chrome offline"
        tone: WorkspaceVM.chromeDevConnected ? "success" : "neutral"
        clickable: true
        tooltipText: WorkspaceVM.chromeDevConnected
                     ? "The coding agent can look at your Chrome tabs. Click for details."
                     : "Click to connect Chrome"
        onClicked: AppState.showWorkspaceTab("agent")
    }

    PillBadge {
        objectName: "pageErrorsPill"
        visible: Boolean(CodingVM.pageErrors.label)
        text: CodingVM.pageErrors.label || ""
        iconName: "close"
        tone: "danger"
        clickable: true
        tooltipText: "Sent with your next message. Click to remove.\n" + (CodingVM.pageErrors.text || "").slice(0, 600)
        onClicked: CodingVM.clearPageErrors()
    }

    PillBadge {
        objectName: "codeUndoPill"
        visible: CodingVM.canUndo
        text: "Undo"
        clickable: true
        tooltipText: "Undo the latest edit"
        onClicked: CodingVM.undoLastEdit()
    }

    PillBadge {
        visible: CodingVM.changedFiles.length > 0
        text: CodingVM.changedFiles.length + (CodingVM.changedFiles.length === 1 ? " file changed" : " files changed")
        iconName: "diffs"
        clickable: true
        tooltipText: "See the changes in Artifacts"
        onClicked: AppState.showWorkspaceTab("artifacts")
    }

    PillBadge {
        visible: CodingVM.hasSession && !CodingVM.running
        text: "New session"
        iconName: "plus"
        clickable: true
        tooltipText: "Start an empty chat with a fresh coding agent"
        onClicked: CodingVM.newSession()
    }
}
