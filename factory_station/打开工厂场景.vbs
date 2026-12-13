' factory_station launcher: double click to open the 3D scene, without any console window.
' Runs with pythonw.exe; any startup error is written to viewer_log.txt.
Option Explicit

Dim fso, sh, here, script, pyw, cmd
Set fso = CreateObject("Scripting.FileSystemObject")
Set sh = CreateObject("WScript.Shell")

here = fso.GetParentFolderName(WScript.ScriptFullName)
script = fso.BuildPath(here, "view_scene.py")

If Not fso.FileExists(script) Then
  MsgBox "view_scene.py not found next to this launcher.", 16, "factory_station"
  WScript.Quit 1
End If

pyw = "C:\Program Files\Python\Python313\pythonw.exe"
If Not fso.FileExists(pyw) Then pyw = "pythonw.exe"

sh.CurrentDirectory = here
cmd = """" & pyw & """ """ & script & """"
sh.Run cmd, 0, False
