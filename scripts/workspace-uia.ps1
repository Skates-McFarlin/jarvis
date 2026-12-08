$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
[Console]::InputEncoding = New-Object Text.UTF8Encoding($false)
[Console]::OutputEncoding = New-Object Text.UTF8Encoding($false)
Add-Type -AssemblyName UIAutomationClient
Add-Type -AssemblyName UIAutomationTypes
$request = ConvertFrom-Json -InputObject ([Console]::In.ReadToEnd())
$elementType = [System.Windows.Automation.AutomationElement]
$scope = [System.Windows.Automation.TreeScope]
$pidCondition = New-Object System.Windows.Automation.PropertyCondition(
    $elementType::ProcessIdProperty, [int]$request.process_id
)

function Selected-Window {
    $top = $elementType::RootElement.FindAll($scope::Children, $pidCondition)
    $same = @($top | Where-Object { -not $_.Current.IsOffscreen })
    if ($same.Count -gt 1) { throw 'An unexpected dialog or window appeared. Review it before continuing.' }
    $window = $elementType::FromHandle([IntPtr][long]$request.handle)
    if ($same.Count -ne 1 -or $window.Current.ProcessId -ne $request.process_id -or
        $window.Current.NativeWindowHandle -ne $same[0].Current.NativeWindowHandle -or
        $window.Current.Name -cne $request.title -or $window.Current.IsOffscreen -or
        -not $window.Current.IsEnabled) { throw 'The selected window changed or is unavailable.' }
    return $window
}

function Named-Control($window, [string]$name, $type) {
    $nameCondition = New-Object System.Windows.Automation.PropertyCondition($elementType::NameProperty, $name)
    $matches = @($window.FindAll($scope::Descendants, $nameCondition) | Where-Object {
        $_.Current.ControlType -eq $type -and $_.Current.ProcessId -eq $request.process_id
    })
    if ($matches.Count -ne 1) { throw "Expected exactly one named control: $name." }
    if (-not $matches[0].Current.IsEnabled -or $matches[0].Current.IsOffscreen) {
        throw "Control is disabled or hidden: $name."
    }
    return $matches[0]
}

try {
    $window = Selected-Window
    $types = [System.Windows.Automation.ControlType]
    $valueType = [System.Windows.Automation.ValuePattern]
    $invokeType = [System.Windows.Automation.InvokePattern]
    $field = Named-Control $window 'Display name' $types::Edit
    $value = $field.GetCurrentPattern($valueType::Pattern)
    switch ($request.action) {
        'inspect' {
            [void](Named-Control $window 'Save setting' $types::Button)
            [void](Named-Control $window 'Close settings' $types::Button)
        }
        'set' {
            if ($value.Current.IsReadOnly) { throw 'Display name is read-only.' }
            $again = Named-Control (Selected-Window) 'Display name' $types::Edit
            if (($field.GetRuntimeId() -join '.') -ne ($again.GetRuntimeId() -join '.')) {
                throw 'Display name changed before entry.'
            }
            $value.SetValue([string]$request.text)
            $window = Selected-Window
            $current = Named-Control $window 'Display name' $types::Edit
            $value = $current.GetCurrentPattern($valueType::Pattern)
            if ($value.Current.Value -cne $request.text) { throw 'The entered value could not be verified.' }
        }
        { $_ -in 'save', 'close' } {
            $name = if ($_ -eq 'save') { 'Save setting' } else { 'Close settings' }
            if ($value.Current.Value -cne $request.text) { throw 'Display name was changed before clicking.' }
            $window = Selected-Window
            $current = Named-Control $window 'Display name' $types::Edit
            if ($current.GetCurrentPattern($valueType::Pattern).Current.Value -cne $request.text) {
                throw 'Display name was changed before clicking.'
            }
            $button = Named-Control $window $name $types::Button
            $button.GetCurrentPattern($invokeType::Pattern).Invoke()
            @{ ok = $true } | ConvertTo-Json -Compress
            exit 0
        }
        'read' {}
        default { throw 'Unknown interaction.' }
    }
    @{ ok = $true; value = [string]$value.Current.Value } | ConvertTo-Json -Compress
} catch {
    @{ ok = $false; detail = $_.Exception.Message } | ConvertTo-Json -Compress
    exit 2
}
