; DocuMind's additions to the Windows installer and uninstaller.
;
; A copy installed from the website starts with no previous data: no chats, documents, settings or
; logs, whoever used DocuMind on this computer before. An in-app update writes update_pending.json
; into the data folder just before it installs, so updates keep the data.
; Models downloaded in Ollama are in Ollama's own folder and are never touched.

!macro DOCUMIND_ERASE_DATA
  RMDir /r "$APPDATA\com.documind.app"
  RMDir /r "$LOCALAPPDATA\com.documind.app"
!macroend

!macro NSIS_HOOK_PREINSTALL
  IfFileExists "$APPDATA\com.documind.app\update_pending.json" documind_install_keep 0
    !insertmacro DOCUMIND_ERASE_DATA
  documind_install_keep:
!macroend

!macro NSIS_HOOK_POSTUNINSTALL
  ; Uninstalling removes everything DocuMind stored (not during an update's reinstall).
  IfFileExists "$APPDATA\com.documind.app\update_pending.json" documind_uninstall_keep 0
    !insertmacro DOCUMIND_ERASE_DATA
  documind_uninstall_keep:
!macroend
