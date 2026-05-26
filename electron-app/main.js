const { app, BrowserWindow, ipcMain, Tray, Menu } = require('electron');
const path = require('path');
const fs = require('fs');

let mainWindow = null;
let tray = null;
let configPath = null;

// ─── Config helpers ───────────────────────────────────────────────────────────

function getConfig() {
  try {
    return JSON.parse(fs.readFileSync(configPath, 'utf8'));
  } catch {
    return null;
  }
}

function saveConfig(config) {
  fs.writeFileSync(configPath, JSON.stringify(config, null, 2));
}

// ─── Janela principal (aponta para o Flask no controlador) ────────────────────

function createMainWindow(ip, port) {
  mainWindow = new BrowserWindow({
    width: 1280,
    height: 800,
    minWidth: 800,
    minHeight: 600,
    webPreferences: {
      preload: path.join(__dirname, 'preload.js'),
      nodeIntegration: false,
      contextIsolation: true,
      // Permite câmera/microfone em URLs HTTP locais (controlador na rede)
      allowRunningInsecureContent: true,
    },
    icon: path.join(__dirname, 'assets', 'icon.ico'),
    title: 'Vision Embarcado',
  });

  const url = `http://${ip}:${port}`;
  mainWindow.loadURL(url);

  // Permite acesso à câmera sem HTTPS (necessário para getUserMedia na LAN)
  mainWindow.webContents.session.setPermissionRequestHandler(
    (_webContents, permission, callback) => {
      const allowed = ['media', 'camera', 'microphone'];
      callback(allowed.includes(permission));
    }
  );

  mainWindow.on('closed', () => {
    mainWindow = null;
  });
}

// ─── Janela de configuração (tela local de IP — sem Flask) ────────────────────

function createSetupWindow() {
  const win = new BrowserWindow({
    width: 440,
    height: 340,
    resizable: false,
    minimizable: false,
    maximizable: false,
    webPreferences: {
      preload: path.join(__dirname, 'preload.js'),
      nodeIntegration: false,
      contextIsolation: true,
    },
    icon: path.join(__dirname, 'assets', 'icon.ico'),
    title: 'Configurar Controlador',
  });

  win.setMenu(null);
  win.loadFile(path.join(__dirname, 'renderer', 'setup.html'));
}

// ─── Bandeja do sistema ───────────────────────────────────────────────────────

function buildTray() {
  const iconPath = path.join(__dirname, 'assets', 'icon.ico');
  tray = new Tray(iconPath);

  const rebuild = () => {
    const cfg = getConfig();
    const label = cfg ? `${cfg.ip}:${cfg.port}` : 'não configurado';
    tray.setContextMenu(
      Menu.buildFromTemplate([
        { label: `Controlador: ${label}`, enabled: false },
        { type: 'separator' },
        {
          label: 'Alterar IP / Porta',
          click: () => createSetupWindow(),
        },
        { type: 'separator' },
        { label: 'Sair', click: () => app.quit() },
      ])
    );
  };

  rebuild();
  tray.setToolTip('Vision Embarcado');
  tray.on('click', () => {
    if (mainWindow) mainWindow.focus();
    else {
      const cfg = getConfig();
      if (cfg) createMainWindow(cfg.ip, cfg.port);
    }
  });
}

// ─── Boot ─────────────────────────────────────────────────────────────────────

app.whenReady().then(() => {
  configPath = path.join(app.getPath('userData'), 'config.json');

  // IPC: salva config vinda do setup.html e abre a janela principal
  ipcMain.on('save-config', (_event, data) => {
    const port = parseInt(data.port, 10) || 5000;
    saveConfig({ ip: data.ip.trim(), port });

    BrowserWindow.getAllWindows().forEach((w) => w.close());

    const cfg = getConfig();
    createMainWindow(cfg.ip, cfg.port);

    if (!tray) buildTray();
  });

  const config = getConfig();

  if (!config || !config.ip) {
    createSetupWindow();
  } else {
    createMainWindow(config.ip, config.port || 5000);
    buildTray();
  }
});

app.on('window-all-closed', () => {
  // Mantém o processo vivo na bandeja (Windows/Linux)
  // O usuário fecha pelo menu "Sair" da bandeja
});
