/* DRL Adaptive Beamforming Dashboard Controller */

// Global State
let ws = null;
let currentExperiment = 'set_attention';
let isRunning = false;
let simulationSpeed = 1.0;

// Rolling metrics history (last 200 points)
const MAX_HISTORY = 200;
const metricsHistory = {
    steps: [], reward: [], error: [], gain: []
};

// Colors matching our CSS variables
const COLORS = {
    cyan: '#00f0ff', blue: '#3a86ff', success: '#00ff88',
    warning: '#ffaa00', danger: '#ff4466',
    gridColor: 'rgba(255, 255, 255, 0.05)', textColor: '#8892a4',
    paperBg: 'rgba(0, 0, 0, 0)', plotBg: 'rgba(0, 0, 0, 0)'
};

const TARGET_COLORS = [
    '#ff4466', '#00ff88', '#00f0ff', '#ffaa00', '#bd00ff', '#fff000', '#ff00aa', '#00aaff',
    '#ff4466', '#00ff88', '#00f0ff', '#ffaa00'
];

// HARDCODED EXPERIMENT METADATA
const EXPERIMENTS = {
    isotropic_8x8: {
        title: 'Isotropic 8×8 UPA',
        icon: '🎯',
        subtitle: 'Baseline Single-Target Tracking',
        description: 'The starting point. An 8×8 Uniform Planar Array with ideal isotropic elements. The SAC agent learns to track a Singer-model maneuvering target using the 2D parametric action space.',
        config: 'config/default_config.yaml',
        checkpoint: 'models/best_by_gain/best_model.zip',
        metrics: { success: '98%', gain: '0.952', error: '1.8°' },
        metricsColor: 'success'
    },
    dipole_nulls: {
        title: 'Dipole Hardware Nulls',
        icon: '⚡',
        subtitle: 'Catastrophic Forgetting',
        description: 'The pivotal failure. Half-wave dipole elements create a radiation null at boresight. When the target crosses the null, pure noise fills the observation buffer, causing catastrophic forgetting that destroys the policy.',
        config: 'config/sac_parametric_dipole.yaml',
        checkpoint: 'models_dipole/best_by_gain/best_model.zip',
        metrics: { success: '~15%', gain: '0.312', error: '13.0°' },
        metricsColor: 'danger'
    },
    masked_sac: {
        title: 'Masked SAC',
        icon: '🛡️',
        subtitle: 'The Outage Filter — 100% Success',
        description: 'A custom SAC variant that zeros out the Critic TD-error during power outages. The agent coasts through hardware nulls using frame-stack memory, intentionally misaligning the beam to exploit side-lobes.',
        config: 'config/sac_dipole_masked.yaml',
        checkpoint: 'models_dipole_masked/best_model/best_model.zip',
        metrics: { success: '100%', gain: '0.864', error: '1.28°' },
        metricsColor: 'success'
    },
    round_robin: {
        title: 'Round Robin',
        icon: '🔄',
        subtitle: 'Multi-Target Heuristic Baseline',
        description: 'A strong classical heuristic that simply iterates through all N targets sequentially. Shared Kalman filters estimate target states, but the radar wastes looks on lost tracks and ignores imminent track losses.',
        config: 'multi_target_8',
        checkpoint: 'round-robin',
        metrics: { success: '76% held', gain: 'N/A', error: '10.0°' },
        metricsColor: 'warning'
    },
    set_attention: {
        title: 'Set-Attention Policy',
        icon: '🧠',
        subtitle: 'Permutation-Equivariant Scheduler',
        description: 'THE BREAKTHROUGH (NEW PAPER). An N-agnostic Set-Attention policy that optimally schedules the beam among N maneuvering targets. It attends to the most at-risk recoverable tracks, halving the angular error compared to round-robin.',
        config: 'multi_target_8',
        checkpoint: 'models_scheduler_sa/best_by_held.zip',
        metrics: { success: '78% held', gain: 'N/A', error: '4.8°' },
        metricsColor: 'success'
    }
};

// UI Elements
const connBadge = document.getElementById('connection-status');
const connLabel = document.getElementById('connection-label');
const algoBadge = document.getElementById('algo-badge');
const epVal = document.getElementById('episode-num');
const stepVal = document.getElementById('step-num');

const statGain = document.getElementById('stat-gain');
const statError = document.getElementById('stat-error');
const statReward = document.getElementById('stat-reward');

const btnPlay = document.getElementById('btn-play');
const btnPause = document.getElementById('btn-pause');
const btnReset = document.getElementById('btn-reset');

// Initialize Dashboard UI
function buildTabBar() {
    const bar = document.getElementById('tab-bar');
    Object.keys(EXPERIMENTS).forEach(key => {
        const exp = EXPERIMENTS[key];
        const tab = document.createElement('div');
        tab.className = `tab ${key === currentExperiment ? 'active' : ''}`;
        tab.innerHTML = `
            <span class="tab-icon">${exp.icon}</span>
            <div class="tab-text">
                <span class="tab-title">${exp.title}</span>
                <span class="tab-subtitle">${exp.subtitle}</span>
            </div>
        `;
        tab.onclick = () => selectExperiment(key);
        bar.appendChild(tab);
    });
    updateBanner(currentExperiment);
}

function updateBanner(key) {
    const exp = EXPERIMENTS[key];
    document.getElementById('exp-title').innerText = `${exp.icon} ${exp.title}`;
    document.getElementById('exp-subtitle').innerText = exp.subtitle;
    document.getElementById('exp-desc').innerText = exp.description;
    
    document.getElementById('exp-val-success').innerText = exp.metrics.success;
    document.getElementById('exp-val-gain').innerText = exp.metrics.gain;
    document.getElementById('exp-val-error').innerText = exp.metrics.error;

    const banner = document.getElementById('exp-banner');
    banner.className = `experiment-banner color-${exp.metricsColor}`;
    
    document.querySelectorAll('.val').forEach(el => {
        el.className = `val color-${exp.metricsColor}`;
    });
}

function selectExperiment(key) {
    currentExperiment = key;
    document.querySelectorAll('.tab').forEach((el, i) => {
        el.className = `tab ${Object.keys(EXPERIMENTS)[i] === key ? 'active' : ''}`;
    });
    updateBanner(key);
    clearPlots();
    startExperiment();
}

// -------------------------------------------------------------------------
// Plotly Initialization
// -------------------------------------------------------------------------
let chartsInitialized = false;

function initPlots() {
    const layoutConfig = {
        paper_bgcolor: COLORS.paperBg, plot_bgcolor: COLORS.plotBg,
        font: { family: 'Outfit', color: COLORS.textColor },
        margin: { l: 40, r: 20, t: 30, b: 40 }
    };

    // 1. Beam Pattern (Surface)
    Plotly.newPlot('plot-beam', [{
        type: 'surface', z: [[0]], x: [[0]], y: [[0]],
        colorscale: 'Viridis', showscale: false
    }], {
        ...layoutConfig,
        scene: {
            xaxis: { title: 'u (sin θ cos φ)', color: COLORS.textColor },
            yaxis: { title: 'v (sin θ sin φ)', color: COLORS.textColor },
            zaxis: { title: 'Gain', range: [0, 1], color: COLORS.textColor },
            camera: { eye: { x: 1.5, y: 1.5, z: 1.2 } }
        }
    }, { responsive: true, displayModeBar: false });

    // 2. Target Tracker (3D Scatter)
    Plotly.newPlot('plot-tracker', [{
        type: 'scatter3d', mode: 'lines+markers',
        x: [0], y: [0], z: [0],
        line: { color: COLORS.danger, width: 3 },
        marker: { size: 5, color: COLORS.danger }
    }, {
        type: 'scatter3d', mode: 'lines',
        x: [0], y: [0], z: [0],
        line: { color: COLORS.cyan, width: 2, dash: 'dot' },
        name: 'Beam Direction'
    }], {
        ...layoutConfig,
        scene: {
            xaxis: { title: 'X (m)' },
            yaxis: { title: 'Y (m)' },
            zaxis: { title: 'Z (m)' }
        },
        showlegend: false
    }, { responsive: true, displayModeBar: false });

    // 3. Phase Weights Heatmap
    Plotly.newPlot('plot-phases', [{
        type: 'heatmap', z: [[0]],
        colorscale: 'RdBu', zmin: -Math.PI, zmax: Math.PI,
        showscale: false
    }], {
        ...layoutConfig,
        xaxis: { title: 'Columns', showgrid: false },
        yaxis: { title: 'Rows', showgrid: false }
    }, { responsive: true, displayModeBar: false });

    // 4. Metrics Line Chart
    Plotly.newPlot('plot-metrics', [
        { y: [], name: 'Gain', line: { color: COLORS.success, width: 2 } },
        { y: [], name: 'Error (°)', line: { color: COLORS.danger, width: 2 }, yaxis: 'y2' }
    ], {
        ...layoutConfig,
        yaxis: { title: 'Normalized Gain', range: [0, 1.1], gridcolor: COLORS.gridColor },
        yaxis2: { title: 'Track Error (°)', overlaying: 'y', side: 'right', range: [0, 20] },
        showlegend: true, legend: { x: 0, y: 1.1, orientation: 'h' }
    }, { responsive: true, displayModeBar: false });

    chartsInitialized = true;
}

function clearPlots() {
    metricsHistory.steps = [];
    metricsHistory.gain = [];
    metricsHistory.error = [];
    metricsHistory.reward = [];
}

// -------------------------------------------------------------------------
// Rendering State Updates
// -------------------------------------------------------------------------
function updateDashboard(data) {
    if (!chartsInitialized) return;

    epVal.innerText = data.episode;
    stepVal.innerText = data.step;
    algoBadge.innerText = data.algorithm.toUpperCase();

    // Beam Pattern
    if (data.beam_pattern) {
        // Convert spherical pattern to u,v grid for nicer plotting
        const u_grid = [], v_grid = [], z_grid = [];
        const THETA = data.beam_pattern.theta;
        const PHI = data.beam_pattern.phi;
        const POW = data.beam_pattern.power;
        
        for (let i = 0; i < THETA.length; i++) {
            const u_row = [], v_row = [], z_row = [];
            for (let j = 0; j < PHI.length; j++) {
                u_row.push(Math.sin(THETA[i]) * Math.cos(PHI[j]));
                v_row.push(Math.sin(THETA[i]) * Math.sin(PHI[j]));
                z_row.push(POW[i][j]);
            }
            u_grid.push(u_row); v_grid.push(v_row); z_grid.push(z_row);
        }
        Plotly.react('plot-beam', [{
            type: 'surface', x: u_grid, y: v_grid, z: z_grid,
            colorscale: 'Viridis', showscale: false
        }], document.getElementById('plot-beam').layout);
    }

    // Phases
    if (data.phases) {
        Plotly.react('plot-phases', [{
            type: 'heatmap', z: data.phases,
            colorscale: 'RdBu', zmin: -Math.PI, zmax: Math.PI, showscale: false
        }], document.getElementById('plot-phases').layout);
    }

    // Tracker
    const traces = [];
    
    const bTh = data.beam_angles[0], bPh = data.beam_angles[1];
    let maxR = 5000; // Default fallback
    if (data.mode === 'multi') {
        data.targets.forEach(t => {
            const r = Math.sqrt(t.x*t.x + t.y*t.y + t.z*t.z);
            if (r > maxR) maxR = r;
        });
    } else {
        const t = data.target;
        maxR = Math.sqrt(t.x*t.x + t.y*t.y + t.z*t.z);
    }
    
    // Extend beam 10% past the furthest target
    const rayLen = maxR * 1.1; 
    
    traces.push({
        type: 'scatter3d', mode: 'lines',
        x: [0, rayLen * Math.sin(bTh) * Math.cos(bPh)],
        y: [0, rayLen * Math.sin(bTh) * Math.sin(bPh)],
        z: [0, rayLen * Math.cos(bTh)],
        line: { color: COLORS.cyan, width: 4, dash: 'solid' },
        name: 'Beam Direction'
    });

    if (data.mode === 'multi') {
        // Draw multiple targets
        statGain.innerText = "N/A";
        statError.innerText = data.metrics.mean_error_deg.toFixed(1) + "°";
        statReward.innerText = data.metrics.reward.toFixed(2);
        
        data.targets.forEach((t, i) => {
            const trj = t.trajectory;
            const xs = trj.map(pt => pt[0]), ys = trj.map(pt => pt[1]), zs = trj.map(pt => pt[2]);
            const color = t.lost ? '#333333' : (t.illuminated ? COLORS.cyan : TARGET_COLORS[i % TARGET_COLORS.length]);
            
            traces.push({
                type: 'scatter3d', mode: 'lines+markers',
                x: xs, y: ys, z: zs,
                line: { color: color, width: t.illuminated ? 4 : 2 },
                marker: { size: t.illuminated ? 8 : 4, color: color },
                name: `Target ${i}`
            });
        });
        
        metricsHistory.gain.push(data.metrics.in_track_frac);
        metricsHistory.error.push(data.metrics.mean_error_deg);
    } else {
        // Single target
        statGain.innerText = data.metrics.gain.toFixed(3);
        statError.innerText = data.metrics.error_deg.toFixed(1) + "°";
        statReward.innerText = data.metrics.reward.toFixed(2);

        const trj = data.target.trajectory;
        const xs = trj.map(pt => pt[0]), ys = trj.map(pt => pt[1]), zs = trj.map(pt => pt[2]);
        traces.push({
            type: 'scatter3d', mode: 'lines+markers',
            x: xs, y: ys, z: zs,
            line: { color: COLORS.danger, width: 3 },
            marker: { size: 5, color: COLORS.danger },
            name: 'Target'
        });
        
        metricsHistory.gain.push(data.metrics.gain);
        metricsHistory.error.push(data.metrics.error_deg);
    }

    Plotly.react('plot-tracker', traces, document.getElementById('plot-tracker').layout);

    // Metrics Line Chart
    metricsHistory.steps.push(data.step);
    if (metricsHistory.steps.length > MAX_HISTORY) {
        metricsHistory.steps.shift();
        metricsHistory.gain.shift();
        metricsHistory.error.shift();
    }
    
    const metricTitle = data.mode === 'multi' ? 'Tracks Held (%)' : 'Gain';
    
    Plotly.react('plot-metrics', [
        { x: metricsHistory.steps, y: metricsHistory.gain, name: metricTitle, line: { color: COLORS.success, width: 2 } },
        { x: metricsHistory.steps, y: metricsHistory.error, name: 'Error (°)', line: { color: COLORS.danger, width: 2 }, yaxis: 'y2' }
    ], document.getElementById('plot-metrics').layout);
}

// -------------------------------------------------------------------------
// WebSocket Logic
// -------------------------------------------------------------------------
function connectWebSocket() {
    ws = new WebSocket('ws://localhost:8765');
    
    ws.onopen = () => {
        connBadge.className = 'dot connected';
        connLabel.innerText = 'CONNECTED';
        // Auto-start default experiment on connection
        startExperiment();
    };
    
    ws.onmessage = (event) => {
        const msg = JSON.parse(event.data);
        if (msg.type === 'state_update') {
            updateDashboard(msg);
        } else if (msg.type === 'status') {
            console.log("[Server]", msg.message);
        } else if (msg.type === 'error') {
            console.error("[Server Error]", msg.message);
            alert("Error: " + msg.message);
        }
    };
    
    ws.onclose = () => {
        connBadge.className = 'dot disconnected';
        connLabel.innerText = 'DISCONNECTED';
        setTimeout(connectWebSocket, 2000);
    };
}

function startExperiment() {
    if (!ws || ws.readyState !== WebSocket.OPEN) return;
    const exp = EXPERIMENTS[currentExperiment];
    ws.send(JSON.stringify({
        type: 'start_experiment',
        experiment_id: currentExperiment,
        config: exp.config,
        checkpoint: exp.checkpoint
    }));
    isRunning = true;
}

// -------------------------------------------------------------------------
// Event Listeners
// -------------------------------------------------------------------------
btnPlay.onclick = startExperiment;
btnPause.onclick = () => { if (ws) ws.send(JSON.stringify({type: 'pause'})); };
btnReset.onclick = () => { if (ws) ws.send(JSON.stringify({type: 'reset'})); clearPlots(); };

// Init
buildTabBar();
initPlots();
connectWebSocket();
