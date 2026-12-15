# Sample WDDM per-process counters for a separate, single-GPU run.
# Launch with pwsh. Forward child stdout after exit. Child stderr inherits the console.
[CmdletBinding()]
param(
    [Parameter(Mandatory)][string]$Executable,
    [Parameter(Mandatory)][string[]]$Arguments,
    [Parameter(Mandatory)][string]$OutputCsv,
    [ValidateRange(1,10000)][int]$IntervalMs = 100
)
$ErrorActionPreference = 'Stop'
if (Test-Path -LiteralPath $OutputCsv) { throw "Choose a new CSV path" }
$class = 'Win32_PerfRawData_GPUPerformanceCounters_GPUProcessMemory'
$null = Get-CimClass -ClassName $class
$info = [System.Diagnostics.ProcessStartInfo]::new()
$info.FileName = (Resolve-Path -LiteralPath $Executable).Path
$info.UseShellExecute = $false
$info.CreateNoWindow = $true
$info.RedirectStandardOutput = $true
$info.StandardOutputEncoding = [System.Text.Encoding]::UTF8
foreach ($item in $Arguments) { $info.ArgumentList.Add($item) }
$timer = [System.Diagnostics.Stopwatch]::StartNew()
$child = [System.Diagnostics.Process]::Start($info)
$result = $child.StandardOutput.ReadToEndAsync()
$rows = [System.Collections.Generic.List[object]]::new()
try {
    while (-not $child.HasExited) {
        $child.Refresh()
        $rss = $child.WorkingSet64
        $instances = Get-CimInstance -ClassName $class |
            Where-Object { $_.Name.StartsWith("pid_$($child.Id)_") }
        foreach ($gpu in $instances) {
            $rows.Add([pscustomobject]@{
                elapsed_ms = $timer.ElapsedMilliseconds
                pid = $child.Id
                instance = $gpu.Name
                dedicated_bytes = $gpu.DedicatedUsage
                shared_bytes = $gpu.SharedUsage
                committed_bytes = $gpu.TotalCommitted
                working_set_bytes = $rss
            })
        }
        if ($child.WaitForExit($IntervalMs)) { break }
    }
    $result.GetAwaiter().GetResult().TrimEnd()
    if ($rows.Count) {
        $rows | Export-Csv -LiteralPath $OutputCsv -NoClobber
    } else { Write-Warning 'No GPU process memory counters observed.' }
    if ($child.ExitCode -ne 0) { throw "Benchmark exited with $($child.ExitCode)" }
} finally {
    $child.Dispose()
}
