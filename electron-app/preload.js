const { contextBridge, ipcRenderer } = require('electron');

// Expõe apenas o necessário para o renderer (setup.html)
// As páginas Flask NÃO recebem nenhum acesso ao Node
contextBridge.exposeInMainWorld('electronAPI', {
  saveConfig: (data) => ipcRenderer.send('save-config', data),
});
