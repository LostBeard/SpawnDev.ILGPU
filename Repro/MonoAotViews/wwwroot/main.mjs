import { dotnet } from './_framework/dotnet.js';
try { const { runMain } = await dotnet.create(); console.log('[report] exit code', await runMain()); }
catch (e) { console.log('[report] the runtime died:', String(e?.stack ?? e).slice(0, 1500)); process.exit(1); }
