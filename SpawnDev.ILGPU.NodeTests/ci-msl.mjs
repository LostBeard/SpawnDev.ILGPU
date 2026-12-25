// PROBE: the Metal code Dawn makes of a WGSL file. node ci-msl.mjs <file.wgsl>   (Dawn prints it: dump_shaders)
import { create, globals } from 'webgpu'
import fs from 'fs'
Object.assign(globalThis, globals)
const gpu = create(['backend=metal', 'enable-dawn-features=dump_shaders,disable_symbol_renaming']), adapter = await gpu.requestAdapter()
const device = await adapter.requestDevice({ requiredFeatures: ['shader-f16', 'subgroups'].filter(f => adapter.features.has(f)) }); globalThis.keep = [gpu, adapter, device]
device.addEventListener('uncapturederror', e => console.log('ERROR ' + e.error.message.slice(0, 500)))
const module = device.createShaderModule({ code: fs.readFileSync(process.argv[2], 'utf8') })
await device.createComputePipelineAsync({ layout: 'auto', compute: { module, entryPoint: 'main' } })
console.log('DONE'); await new Promise(r => setTimeout(r, 300)); process.exit(0)
