param(
    [string]$Command = 'ping',
    [ValidateRange(1, 65535)]
    [int]$Port = 19846,
    [ValidateRange(1, 300)]
    [int]$TimeoutSeconds = 30
)

# Sends one read-only command to the running dev client's status bridge and prints the JSON reply.
# Example: tools/bridge.ps1 -Command rendererStatus

$ErrorActionPreference = 'Stop'

$RequestId = [Guid]::NewGuid().ToString('D')
$RequestJson = [ordered]@{ cmd = $Command; requestId = $RequestId } | ConvertTo-Json -Compress
$Deadline = (Get-Date).AddSeconds($TimeoutSeconds)

$Client = [System.Net.Sockets.TcpClient]::new()
try {
    if (-not $Client.ConnectAsync('127.0.0.1', $Port).Wait([TimeSpan]::FromSeconds($TimeoutSeconds))) {
        throw "Bridge connection to port $Port timed out after $TimeoutSeconds s."
    }
    $Stream = $Client.GetStream()
    $Utf8 = New-Object System.Text.UTF8Encoding($false)
    $Writer = [System.IO.StreamWriter]::new($Stream, $Utf8)
    $Writer.NewLine = "`n"
    $Writer.AutoFlush = $true
    $Writer.WriteLine($RequestJson)
    $ReadTask = [System.IO.StreamReader]::new($Stream, $Utf8).ReadToEndAsync()
    $Remaining = [int][Math]::Max(1, ($Deadline - (Get-Date)).TotalMilliseconds)
    if (-not $ReadTask.Wait($Remaining)) {
        throw "Bridge command '$Command' timed out after $TimeoutSeconds s."
    }
    $ResponseText = $ReadTask.Result
} finally {
    $Client.Close()
}

$Response = $ResponseText | ConvertFrom-Json
if ($Response.requestId -ne $RequestId -or $Response.command -ne $Command) {
    throw "Bridge reply does not match request '$Command' ($RequestId)."
}
Write-Output $ResponseText
