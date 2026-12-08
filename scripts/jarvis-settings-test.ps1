$ErrorActionPreference = 'Stop'
$Title = $env:JARVIS_SETTINGS_TEST_TITLE
$SettingsFile = $env:JARVIS_SETTINGS_TEST_FILE
$Variant = $env:JARVIS_SETTINGS_TEST_VARIANT
if (-not $Title -or -not $SettingsFile -or $Variant -notin 'normal', 'missing', 'dialog') {
    throw 'Missing Settings Test launch parameters.'
}
Add-Type -AssemblyName PresentationFramework
Add-Type -AssemblyName PresentationCore
Add-Type -AssemblyName WindowsBase

$form = New-Object Windows.Window
$form.Title = $Title
$form.Width = 405
$form.SizeToContent = 'Height'
$form.WindowStartupLocation = 'CenterScreen'
$form.ResizeMode = 'NoResize'

$panel = New-Object Windows.Controls.StackPanel
$panel.Margin = '16'
$form.Content = $panel
$label = New-Object Windows.Controls.Label
$label.Content = 'Display name'
$panel.Children.Add($label) | Out-Null
$field = New-Object Windows.Controls.TextBox
[Windows.Automation.AutomationProperties]::SetName($field, 'Display name')
$field.Margin = '0,0,0,14'
$field.MaxLength = 120
$field.Text = if ([IO.File]::Exists($SettingsFile)) {
    [IO.File]::ReadAllText($SettingsFile, [Text.Encoding]::UTF8)
} else { 'Guest' }
if ($Variant -ne 'missing') { $panel.Children.Add($field) | Out-Null }

$buttons = New-Object Windows.Controls.StackPanel
$buttons.Orientation = 'Horizontal'
$panel.Children.Add($buttons) | Out-Null
$save = New-Object Windows.Controls.Button
$save.Content = 'Save setting'
$save.Padding = '10,4'
$save.Margin = '0,0,8,0'
$save.Add_Click({
    try {
        $stage = $SettingsFile + '.tmp'
        [IO.File]::WriteAllText($stage, $field.Text, (New-Object Text.UTF8Encoding($false)))
        if ([IO.File]::Exists($SettingsFile)) { [IO.File]::Replace($stage, $SettingsFile, [NullString]::Value) }
        else { [IO.File]::Move($stage, $SettingsFile) }
    } catch {
        [void][Windows.MessageBox]::Show($form, 'Unable to save the setting.', 'Settings error')
    }
})
$buttons.Children.Add($save) | Out-Null

$close = New-Object Windows.Controls.Button
$close.Content = 'Close settings'
$close.Padding = '10,4'
$close.Add_Click({ $form.Close() })
$buttons.Children.Add($close) | Out-Null

if ($Variant -eq 'dialog') {
    $timer = New-Object Windows.Threading.DispatcherTimer
    $timer.Interval = [TimeSpan]::FromMilliseconds(350)
    $timer.Add_Tick({
        $timer.Stop()
        [void][Windows.MessageBox]::Show($form, 'Fixture dialog.', 'Unexpected dialog')
    })
    $timer.Start()
}
[void]$form.ShowDialog()
