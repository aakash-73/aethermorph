import { defineConfig } from 'vite'
import path from 'path'

export default defineConfig({
    resolve: {
        alias: {
            '/ort-wasm': path.resolve(process.cwd(), 'public/ort-wasm')
        }
    },
    build: {
        target: 'esnext',
    },
    optimizeDeps: {
        exclude: ['onnxruntime-web']
    },
    server: {
        port: 5173,
        headers: {
            'Cross-Origin-Opener-Policy': 'same-origin',
            'Cross-Origin-Embedder-Policy': 'require-corp',
        }
    }
})
