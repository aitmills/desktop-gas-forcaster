#define MyAppName "Unified Demand Workbench"
#define MyAppVersion "0.8.0-preview"
#define MyAppPublisher "Unified Demand Workbench"
#define MyAppExeName "UnifiedDemandWorkbench.exe"

[Setup]
AppId={{6AF9A9FC-9B16-4E38-932B-365B85533D5F}
AppName={#MyAppName}
AppVersion={#MyAppVersion}
AppPublisher={#MyAppPublisher}
DefaultDirName={localappdata}\Programs\Unified Demand Workbench
DefaultGroupName={#MyAppName}
DisableProgramGroupPage=yes
PrivilegesRequired=lowest
OutputDir=..\dist
OutputBaseFilename=UnifiedDemandWorkbench-Setup-{#MyAppVersion}
Compression=lzma2/fast
SolidCompression=yes
WizardStyle=modern
ArchitecturesAllowed=x64compatible
UninstallDisplayIcon={app}\{#MyAppExeName}
VersionInfoVersion=0.8.0.0
VersionInfoProductName={#MyAppName}
VersionInfoProductVersion=0.8.0.0

[Tasks]
Name: "desktopicon"; Description: "Create a desktop shortcut"; GroupDescription: "Additional shortcuts:"; Flags: unchecked

[Files]
Source: "..\{#MyAppExeName}"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\launch.pyw"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\README.md"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\native_workbench\*.py"; DestDir: "{app}\native_workbench"; Flags: ignoreversion
Source: "..\native_workbench\requirements*.lock.txt"; DestDir: "{app}\native_workbench"; Flags: ignoreversion
Source: "..\model-provider\*"; DestDir: "{app}\model-provider"; Excludes: "*.pyc,*\__pycache__\*"; Flags: ignoreversion recursesubdirs createallsubdirs
Source: "..\tools\python\*"; DestDir: "{app}\tools\python"; Excludes: "*.pyc,*.pyo,*.whl,*\__pycache__\*,*\tests\*,*\test\*"; Flags: ignoreversion recursesubdirs createallsubdirs
Source: "..\tools\native-site\*"; DestDir: "{app}\tools\native-site"; Excludes: "*.pyc,*\__pycache__\*,*\tests\*,PyQt6\Qt6\qml\*,PyQt6\Qt6\plugins\webview\*,QtWebChannel.*,QtWebSockets.*,Qt6WebChannel*.dll,Qt6WebSockets.dll"; Flags: ignoreversion recursesubdirs createallsubdirs
Source: "..\tools\weather-site\*"; DestDir: "{app}\tools\weather-site"; Excludes: "*.pyc,*\__pycache__\*,*\tests\*"; Flags: ignoreversion recursesubdirs createallsubdirs

[InstallDelete]
Type: files; Name: "{app}\capabilities.json"
Type: files; Name: "{app}\config.json"
Type: files; Name: "{app}\reference-pilot\pilot_metrics.json"
Type: files; Name: "{app}\reference-pilot\xdriver_expected_effect_h1.jsonl"
Type: files; Name: "{app}\reference-pilot\xdriver_expected_effect_h24.jsonl"
Type: dirifempty; Name: "{app}\reference-pilot"
Type: files; Name: "{app}\server.ps1"
Type: files; Name: "{app}\config.development.json"
Type: files; Name: "{app}\tools\duckdb.exe"
Type: files; Name: "{app}\app\app.js"
Type: files; Name: "{app}\app\core.mjs"
Type: files; Name: "{app}\app\index.html"
Type: files; Name: "{app}\app\models.mjs"
Type: files; Name: "{app}\app\styles.css"
Type: files; Name: "{app}\app\synthetic.mjs"

[Icons]
Name: "{autoprograms}\{#MyAppName}"; Filename: "{app}\{#MyAppExeName}"; WorkingDir: "{app}"
Name: "{autodesktop}\{#MyAppName}"; Filename: "{app}\{#MyAppExeName}"; WorkingDir: "{app}"; Tasks: desktopicon

[Run]
Filename: "{app}\{#MyAppExeName}"; Description: "Launch {#MyAppName}"; Flags: nowait postinstall skipifsilent
