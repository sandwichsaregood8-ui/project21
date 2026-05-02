import * as THREE from 'three';

// --- Utility for FBOs ---
function createFBO(w, h) {
    return new THREE.WebGLRenderTarget(w, h, {
        type: THREE.HalfFloatType, format: THREE.RGBAFormat,
        minFilter: THREE.LinearFilter, magFilter: THREE.LinearFilter,
        depthBuffer: false, stencilBuffer: false,
    });
}

class FluidSimulation {
    constructor(renderer, width, height) {
        this.renderer = renderer;
        this.gridW = Math.floor(width / 4);
        this.gridH = Math.floor(height / 4);
        this.scene = new THREE.Scene();
        this.camera = new THREE.OrthographicCamera(-1, 1, 1, -1, 0, 1);
        this.quad = new THREE.Mesh(new THREE.PlaneGeometry(2, 2));
        this.scene.add(this.quad);
        this.velocity = { read: createFBO(this.gridW, this.gridH), write: createFBO(this.gridW, this.gridH) };
        this.density = { read: createFBO(this.gridW, this.gridH), write: createFBO(this.gridW, this.gridH) };
        this.pressure = { read: createFBO(this.gridW, this.gridH), write: createFBO(this.gridW, this.gridH) };
        this.divergence = createFBO(this.gridW, this.gridH);
        this.initShaders();
        this.mouse = new THREE.Vector2(0, 0);
        this.prevMouse = new THREE.Vector2(0, 0);
        this.velocityMouse = new THREE.Vector2(0, 0);
        this.isMouseDown = false;
        const handleMove = (x, y) => {
            this.prevMouse.copy(this.mouse);
            this.mouse.set(x / window.innerWidth, 1 - y / window.innerHeight);
            this.velocityMouse.add(new THREE.Vector2().subVectors(this.mouse, this.prevMouse));
        };
        window.addEventListener('mousemove', (e) => handleMove(e.clientX, e.clientY));
        window.addEventListener('touchmove', (e) => handleMove(e.touches[0].clientX, e.touches[0].clientY));
        window.addEventListener('mousedown', () => this.isMouseDown = true);
        window.addEventListener('mouseup', () => this.isMouseDown = false);
        window.addEventListener('touchstart', () => this.isMouseDown = true);
        window.addEventListener('touchend', () => this.isMouseDown = false);
    }
    initShaders() {
        const v = `varying vec2 vUv; void main() { vUv = uv; gl_Position = vec4(position, 1.0); }`;
        this.advectShader = new THREE.ShaderMaterial({
            vertexShader: v,
            fragmentShader: `precision highp float; varying vec2 vUv; uniform sampler2D uVelocity, uTarget; uniform vec2 uTexelSize; uniform float uDt, uDissipation;
                void main() { vec2 pos = vUv - uDt * texture2D(uVelocity, vUv).xy * uTexelSize; gl_FragColor = uDissipation * texture2D(uTarget, pos); }`,
            uniforms: { uVelocity: { value: null }, uTarget: { value: null }, uTexelSize: { value: new THREE.Vector2(1/this.gridW, 1/this.gridH) }, uDt: { value: 0.016 }, uDissipation: { value: 0.99 } }
        });
        this.forceShader = new THREE.ShaderMaterial({
            vertexShader: v,
            fragmentShader: `precision highp float; varying vec2 vUv; uniform sampler2D uTarget; uniform vec2 uMouse; uniform vec3 uForce; uniform float uRadius;
                void main() { vec2 diff = vUv - uMouse; float dist = exp(-dot(diff, diff) / uRadius); gl_FragColor = texture2D(uTarget, vUv) + vec4(uForce * dist, 1.0); }`,
            uniforms: { uTarget: { value: null }, uMouse: { value: new THREE.Vector2() }, uForce: { value: new THREE.Vector3() }, uRadius: { value: 0.0005 } }
        });
        this.divergenceShader = new THREE.ShaderMaterial({
            vertexShader: v,
            fragmentShader: `precision highp float; varying vec2 vUv; uniform sampler2D uVelocity; uniform vec2 uTexelSize;
                void main() { float L = texture2D(uVelocity, vUv - vec2(uTexelSize.x, 0.0)).x; float R = texture2D(uVelocity, vUv + vec2(uTexelSize.x, 0.0)).x; float B = texture2D(uVelocity, vUv - vec2(0.0, uTexelSize.y)).y; float T = texture2D(uVelocity, vUv + vec2(0.0, uTexelSize.y)).y; gl_FragColor = vec4(0.5 * (R - L + T - B), 0.0, 0.0, 1.0); }`,
            uniforms: { uVelocity: { value: null }, uTexelSize: { value: new THREE.Vector2(1/this.gridW, 1/this.gridH) } }
        });
        this.pressureShader = new THREE.ShaderMaterial({
            vertexShader: v,
            fragmentShader: `precision highp float; varying vec2 vUv; uniform sampler2D uPressure, uDivergence; uniform vec2 uTexelSize;
                void main() { float L = texture2D(uPressure, vUv - vec2(uTexelSize.x, 0.0)).x; float R = texture2D(uPressure, vUv + vec2(uTexelSize.x, 0.0)).x; float B = texture2D(uPressure, vUv - vec2(0.0, uTexelSize.y)).x; float T = texture2D(uPressure, vUv + vec2(0.0, uTexelSize.y)).x; float div = texture2D(uDivergence, vUv).x; gl_FragColor = vec4((L + R + B + T - div) * 0.25, 0.0, 0.0, 1.0); }`,
            uniforms: { uPressure: { value: null }, uDivergence: { value: null }, uTexelSize: { value: new THREE.Vector2(1/this.gridW, 1/this.gridH) } }
        });
        this.gradientSubtractShader = new THREE.ShaderMaterial({
            vertexShader: v,
            fragmentShader: `precision highp float; varying vec2 vUv; uniform sampler2D uPressure, uVelocity; uniform vec2 uTexelSize;
                void main() { float L = texture2D(uPressure, vUv - vec2(uTexelSize.x, 0.0)).x; float R = texture2D(uPressure, vUv + vec2(uTexelSize.x, 0.0)).x; float B = texture2D(uPressure, vUv - vec2(0.0, uTexelSize.y)).x; float T = texture2D(uPressure, vUv + vec2(0.0, uTexelSize.y)).x; vec2 vel = texture2D(uVelocity, vUv).xy; gl_FragColor = vec4(vel - 0.5 * vec2(R - L, T - B), 0.0, 1.0); }`,
            uniforms: { uPressure: { value: null }, uVelocity: { value: null }, uTexelSize: { value: new THREE.Vector2(1/this.gridW, 1/this.gridH) } }
        });
    }
    resize(width, height) {
        this.gridW = Math.floor(width / 4);
        this.gridH = Math.floor(height / 4);
        this.velocity.read.setSize(this.gridW, this.gridH);
        this.velocity.write.setSize(this.gridW, this.gridH);
        this.density.read.setSize(this.gridW, this.gridH);
        this.density.write.setSize(this.gridW, this.gridH);
        this.pressure.read.setSize(this.gridW, this.gridH);
        this.pressure.write.setSize(this.gridW, this.gridH);
        this.divergence.setSize(this.gridW, this.gridH);
        const texelSize = new THREE.Vector2(1/this.gridW, 1/this.gridH);
        this.advectShader.uniforms.uTexelSize.value.copy(texelSize);
        this.divergenceShader.uniforms.uTexelSize.value.copy(texelSize);
        this.pressureShader.uniforms.uTexelSize.value.copy(texelSize);
        this.gradientSubtractShader.uniforms.uTexelSize.value.copy(texelSize);
    }
    step(dt) {
        this.advectShader.uniforms.uDt.value = dt;
        this.quad.material = this.advectShader;
        this.advectShader.uniforms.uVelocity.value = this.velocity.read.texture;
        this.advectShader.uniforms.uTarget.value = this.velocity.read.texture;
        this.advectShader.uniforms.uDissipation.value = 0.99;
        this.renderer.setRenderTarget(this.velocity.write);
        this.renderer.render(this.scene, this.camera);
        this.swapVelocity();
        this.advectShader.uniforms.uTarget.value = this.density.read.texture;
        this.advectShader.uniforms.uDissipation.value = 0.98;
        this.renderer.setRenderTarget(this.density.write);
        this.renderer.render(this.scene, this.camera);
        this.swapDensity();
        if (this.velocityMouse.length() > 0.0001 || this.isMouseDown) {
            this.quad.material = this.forceShader;
            this.forceShader.uniforms.uMouse.value.copy(this.mouse);
            this.forceShader.uniforms.uRadius.value = 0.0005;
            this.forceShader.uniforms.uForce.value.set(this.velocityMouse.x * 50, this.velocityMouse.y * 50, 0);
            this.forceShader.uniforms.uTarget.value = this.velocity.read.texture;
            this.renderer.setRenderTarget(this.velocity.write);
            this.renderer.render(this.scene, this.camera);
            this.swapVelocity();
            const col = new THREE.Color().setHSL((Date.now() % 5000) / 5000, 0.8, 0.5);
            this.forceShader.uniforms.uForce.value.set(col.r, col.g, col.b);
            this.forceShader.uniforms.uTarget.value = this.density.read.texture;
            this.renderer.setRenderTarget(this.density.write);
            this.renderer.render(this.scene, this.camera);
            this.swapDensity();
        }
        this.quad.material = this.divergenceShader;
        this.divergenceShader.uniforms.uVelocity.value = this.velocity.read.texture;
        this.renderer.setRenderTarget(this.divergence);
        this.renderer.render(this.scene, this.camera);
        this.quad.material = this.pressureShader;
        this.pressureShader.uniforms.uDivergence.value = this.divergence.texture;
        for (let i = 0; i < 20; i++) {
            this.pressureShader.uniforms.uPressure.value = this.pressure.read.texture;
            this.renderer.setRenderTarget(this.pressure.write);
            this.renderer.render(this.scene, this.camera);
            this.swapPressure();
        }
        this.quad.material = this.gradientSubtractShader;
        this.gradientSubtractShader.uniforms.uPressure.value = this.pressure.read.texture;
        this.gradientSubtractShader.uniforms.uVelocity.value = this.velocity.read.texture;
        this.renderer.setRenderTarget(this.velocity.write);
        this.renderer.render(this.scene, this.camera);
        this.swapVelocity();
        this.renderer.setRenderTarget(null);
        this.velocityMouse.multiplyScalar(0.9);
    }
    swapVelocity() { [this.velocity.read, this.velocity.write] = [this.velocity.write, this.velocity.read]; }
    swapDensity() { [this.density.read, this.density.write] = [this.density.write, this.density.read]; }
    swapPressure() { [this.pressure.read, this.pressure.write] = [this.pressure.write, this.pressure.read]; }
}

const PRESETS = [
    { name: "Deep Bento", color1: "#1a1a2e", color2: "#16213e", color3: "#0f3460", noiseScale: 3, noiseStrength: 0.1, fluidInfluence: 0.5, grain: 0.03, bento: 1, chrome: 0, elite: 0 },
    { name: "Liquid Mercury", color1: "#ffffff", color2: "#888888", color3: "#444444", noiseScale: 5, noiseStrength: 0.2, fluidInfluence: 1.0, grain: 0.05, bento: 0, chrome: 1, elite: 0 },
    { name: "Iridescent Dream", color1: "#ff00ff", color2: "#00ffff", color3: "#ffff00", noiseScale: 2, noiseStrength: 0.3, fluidInfluence: 0.8, grain: 0.02, bento: 0, chrome: 1, elite: 1 },
    { name: "Midnight Nebula", color1: "#000000", color2: "#1a0b2e", color3: "#4b0082", noiseScale: 2, noiseStrength: 0.4, fluidInfluence: 1.2, grain: 0.08, bento: 0, chrome: 0, elite: 1 }
];
for(let i=0; i<146; i++) {
    PRESETS.push({
        name: `Elite ${i+5}`,
        color1: `#${Math.floor(Math.random()*16777215).toString(16).padStart(6,'0')}`,
        color2: `#${Math.floor(Math.random()*16777215).toString(16).padStart(6,'0')}`,
        color3: `#${Math.floor(Math.random()*16777215).toString(16).padStart(6,'0')}`,
        noiseScale: Math.random()*20,
        noiseStrength: Math.random()*0.5,
        fluidInfluence: Math.random()*1.5,
        grain: Math.random() * 0.1,
        bento: Math.random()>0.5?1:0,
        chrome: Math.random()>0.8?1:0,
        elite: Math.random()>0.5?1:0
    });
}

const SUPER_FRAGMENT_SHADER = `
    precision highp float;
    varying vec2 vUv;
    uniform float uTime, uNoiseScale, uNoiseStrength, uFluidInfluence, uGrain, uEliteMode, uBentoMode, uChromeMode;
    uniform sampler2D uFluid;
    uniform vec3 uColor1, uColor2, uColor3;
    vec3 permute(vec3 x) { return mod(((x*34.0)+1.0)*x, 289.0); }
    float snoise(vec2 v){
      const vec4 C = vec4(0.211324865405187, 0.366025403784439, -0.577350269189626, 0.024390243902439);
      vec2 i  = floor(v + dot(v, C.yy) );
      vec2 x0 = v -   i + dot(i, C.xx);
      vec2 i1 = (x0.x > x0.y) ? vec2(1.0, 0.0) : vec2(0.0, 1.0);
      vec4 x12 = x0.xyxy + C.xxzz; x12.xy -= i1; i = mod(i, 289.0);
      vec3 p = permute( permute( i.y + vec3(0.0, i1.y, 1.0 )) + i.x + vec3(0.0, i1.x, 1.0 ));
      vec3 m = max(0.5 - vec3(dot(x0,x0), dot(x12.xy,x12.xy), dot(x12.zw,x12.zw)), 0.0);
      m = m*m; m = m*m;
      vec3 x = 2.0 * fract(p * C.www) - 1.0;
      vec3 h = abs(x) - 0.5;
      vec3 ox = floor(x + 0.5);
      vec3 a0 = x - ox;
      m *= 1.79284291400159 - 0.85373472095314 * ( a0*a0 + h*h );
      vec3 g; g.x = a0.x * x0.x + h.x * x0.y; g.yz = a0.yz * x12.xz + h.yz * x12.yw;
      return 130.0 * dot(m, g);
    }
    void main() {
        vec2 uv = vUv;
        vec4 fluid = texture2D(uFluid, uv);
        float n = snoise(uv * uNoiseScale + uTime * 0.1);
        vec2 dUv = uv + n * uNoiseStrength + fluid.xy * uFluidInfluence;
        vec3 col = mix(uColor1, uColor2, dUv.x);
        col = mix(col, uColor3, dUv.y);
        if (uEliteMode > 0.5) {
            for(float i=1.0; i<4.0; i++) { dUv.x += 0.3/i*sin(i*3.0*dUv.y+uTime); dUv.y += 0.3/i*cos(i*3.0*dUv.x+uTime); }
            col = mix(col, vec3(0.0), sin(dUv.x + dUv.y)*0.5+0.5);
        }
        if (uBentoMode > 0.5) { col = mix(col * 1.2, col * 0.8, smoothstep(0.4, 0.41, length(uv - 0.5))); }
        if (uChromeMode > 0.5) { col = mix(col, vec3(1.0), smoothstep(0.0, 0.1, sin(dUv.x * 10.0 + uTime) * cos(dUv.y * 10.0 + uTime)) * 0.5); }
        col += (fract(sin(dot(uv, vec2(12.9898,78.233)*uTime)) * 43758.5453) - 0.5) * uGrain;
        gl_FragColor = vec4(col, 1.0);
    }
`;

class ShaderGenerator {
    constructor() {
        this.canvas = document.querySelector('#main-canvas');
        this.renderer = new THREE.WebGLRenderer({ canvas: this.canvas, antialias: true });
        this.scene = new THREE.Scene();
        this.camera = new THREE.OrthographicCamera(-1, 1, 1, -1, 0, 1);
        this.fluid = new FluidSimulation(this.renderer, window.innerWidth, window.innerHeight);
        this.init();
        window.addEventListener('resize', () => this.onResize());
        this.onResize();
        this.setupUI();
        this.animate();
    }
    init() {
        this.uniforms = {
            uTime: { value: 0 }, uFluid: { value: null },
            uNoiseScale: { value: 3.0 }, uNoiseStrength: { value: 0.1 }, uFluidInfluence: { value: 0.5 },
            uColor1: { value: new THREE.Color(0x1a1a2e) }, uColor2: { value: new THREE.Color(0x16213e) }, uColor3: { value: new THREE.Color(0x0f3460) },
            uGrain: { value: 0.03 }, uEliteMode: { value: 0.0 }, uBentoMode: { value: 1.0 }, uChromeMode: { value: 0.0 }
        };
        this.material = new THREE.ShaderMaterial({ uniforms: this.uniforms, vertexShader: `varying vec2 vUv; void main() { vUv = uv; gl_Position = vec4(position, 1.0); }`, fragmentShader: SUPER_FRAGMENT_SHADER });
        this.scene.add(new THREE.Mesh(new THREE.PlaneGeometry(2, 2), this.material));
    }
    setupUI() {
        const select = document.getElementById('preset-select');
        PRESETS.forEach((p, i) => { const opt = document.createElement('option'); opt.value = i; opt.textContent = p.name; select.appendChild(opt); });
        select.addEventListener('change', (e) => this.applyPreset(PRESETS[e.target.value]));
        const controls = document.getElementById('controls');
        const params = [
            { id: 'noiseScale', label: 'Noise Scale', min: 0, max: 20, step: 0.1, key: 'uNoiseScale' },
            { id: 'noiseStrength', label: 'Noise Strength', min: 0, max: 0.5, step: 0.01, key: 'uNoiseStrength' },
            { id: 'fluidInf', label: 'Fluid Influence', min: 0, max: 2, step: 0.1, key: 'uFluidInfluence' },
            { id: 'grain', label: 'Grain', min: 0, max: 0.2, step: 0.01, key: 'uGrain' }
        ];
        params.forEach(p => {
            const group = document.createElement('div'); group.className = 'control-group';
            group.innerHTML = `<label>${p.label}</label><input type="range" id="${p.id}" min="${p.min}" max="${p.max}" step="${p.step}" value="${this.uniforms[p.key].value}">`;
            controls.appendChild(group);
            group.querySelector('input').addEventListener('input', (e) => { this.uniforms[p.key].value = parseFloat(e.target.value); });
        });
        document.getElementById('toggle-elite').addEventListener('click', (e) => {
            this.uniforms.uEliteMode.value = this.uniforms.uEliteMode.value > 0.5 ? 0 : 1;
            e.target.textContent = `Toggle Elite Mode: ${this.uniforms.uEliteMode.value > 0.5 ? 'ON' : 'OFF'}`;
        });
        document.getElementById('export-vanilla').addEventListener('click', () => this.exportCode('vanilla'));
        document.getElementById('export-react').addEventListener('click', () => this.exportCode('react'));
        document.querySelector('.close').addEventListener('click', () => document.getElementById('export-modal').classList.add('hidden'));
        document.getElementById('copy-code').addEventListener('click', async (e) => {
            const code = document.getElementById('export-code').value;
            try {
                await navigator.clipboard.writeText(code);
                const oldText = e.target.textContent;
                e.target.textContent = 'Copied!';
                setTimeout(() => e.target.textContent = oldText, 2000);
            } catch (err) {
                document.getElementById('export-code').select();
                document.execCommand('copy');
            }
        });
    }
    applyPreset(p) {
        this.uniforms.uColor1.value.set(p.color1); this.uniforms.uColor2.value.set(p.color2); this.uniforms.uColor3.value.set(p.color3);
        this.uniforms.uNoiseScale.value = p.noiseScale; this.uniforms.uNoiseStrength.value = p.noiseStrength; this.uniforms.uFluidInfluence.value = p.fluidInfluence;
        this.uniforms.uGrain.value = p.grain || 0.03;
        this.uniforms.uBentoMode.value = p.bento; this.uniforms.uChromeMode.value = p.chrome; this.uniforms.uEliteMode.value = p.elite;
        document.getElementById('noiseScale').value = p.noiseScale; document.getElementById('noiseStrength').value = p.noiseStrength;
        document.getElementById('fluidInf').value = p.fluidInfluence; document.getElementById('grain').value = this.uniforms.uGrain.value;
    }
    exportCode(type) {
        const u = this.uniforms;
        const frag = SUPER_FRAGMENT_SHADER.replace('uniform sampler2D uFluid;', '').replace('texture2D(uFluid, uv)', 'vec4(0.0)');
        let code = type === 'vanilla' ?
            `const material = new THREE.ShaderMaterial({ uniforms: { uTime: { value: 0 }, uNoiseScale: { value: ${u.uNoiseScale.value} }, uNoiseStrength: { value: ${u.uNoiseStrength.value} }, uGrain: { value: ${u.uGrain.value} }, uColor1: { value: new THREE.Color("${u.uColor1.value.getStyle()}") }, uColor2: { value: new THREE.Color("${u.uColor2.value.getStyle()}") }, uColor3: { value: new THREE.Color("${u.uColor3.value.getStyle()}") }, uEliteMode: { value: ${u.uEliteMode.value} }, uBentoMode: { value: ${u.uBentoMode.value} }, uChromeMode: { value: ${u.uChromeMode.value} } }, vertexShader: \`varying vec2 vUv; void main() { vUv = uv; gl_Position = vec4(position, 1.0); }\`, fragmentShader: \`${frag}\` });` :
            `import { useFrame } from '@react-three/fiber'; import { useMemo, useRef } from 'react'; import * as THREE from 'three'; const Elite = () => { const uniforms = useMemo(() => ({ uTime: { value: 0 }, uNoiseScale: { value: ${u.uNoiseScale.value} }, uNoiseStrength: { value: ${u.uNoiseStrength.value} }, uGrain: { value: ${u.uGrain.value} }, uColor1: { value: new THREE.Color("${u.uColor1.value.getStyle()}") }, uColor2: { value: new THREE.Color("${u.uColor2.value.getStyle()}") }, uColor3: { value: new THREE.Color("${u.uColor3.value.getStyle()}") }, uEliteMode: { value: ${u.uEliteMode.value} }, uBentoMode: { value: ${u.uBentoMode.value} }, uChromeMode: { value: ${u.uChromeMode.value} } }), []); useFrame(s => uniforms.uTime.value = s.clock.getElapsedTime()); return <mesh><planeGeometry args={[2,2]}/><shaderMaterial uniforms={uniforms} vertexShader={\`varying vec2 vUv; void main() { vUv = uv; gl_Position = vec4(position, 1.0); }\`} fragmentShader={\`${frag}\`}/></mesh>; };`;
        document.getElementById('export-code').value = code;
        document.getElementById('export-modal').classList.remove('hidden');
    }
    onResize() {
        const w = window.innerWidth, h = window.innerHeight;
        this.renderer.setSize(w, h);
        if (this.fluid) this.fluid.resize(w, h);
    }
    animate() {
        requestAnimationFrame(() => this.animate());
        this.fluid.step(0.016);
        this.uniforms.uTime.value += 0.016;
        this.uniforms.uFluid.value = this.fluid.density.read.texture;
        this.renderer.render(this.scene, this.camera);
    }
}
new ShaderGenerator();
