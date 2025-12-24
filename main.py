import mujoco
import mujoco.viewer
import nengo
import numpy as np
import time
import matplotlib.pyplot as plt
import glfw
import threading
from flask import Flask, render_template, request

# --- Flask Web Server Setup ---
app = Flask(__name__, template_folder='.')
button_commands = {
    "step_fl": 0.0, "step_fr": 0.0, "step_bl": 0.0, "step_br": 0.0,
    "walk": 0.0, "turn": 0.0
}

@app.route('/')
def index():
    return render_template('controls.html')

@app.route('/command', methods=['POST'])
def command():
    cmd_data = request.get_json()
    command_type = cmd_data.get('command')
    value = cmd_data.get('value', 1.0)

    def reset_step(key):
        time.sleep(0.3)
        button_commands[key] = 0.0

    if command_type == 'walk':
        button_commands['walk'] = value
        button_commands['turn'] = 0.0
    elif command_type == 'stop':
        # Reset all commands to zero when stop is pressed
        for key in button_commands: button_commands[key] = 0.0
    elif command_type == 'turn_left':
        button_commands['turn'] = 1.0
        button_commands['walk'] = 0.0 # Stop walking when turning
    elif command_type == 'turn_right':
        button_commands['turn'] = -1.0
        button_commands['walk'] = 0.0
    elif command_type in button_commands:
        button_commands[command_type] = value
        threading.Thread(target=reset_step, args=(command_type,)).start()

    return {"status": "success"}

def run_flask():
    print("\n--- Starting Control Interface Server ---")
    print("Open browser to: http://127.0.0.1:5000")
    print("-----------------------------------------\n")
    app.run(host='0.0.0.0', port=5000, debug=False, use_reloader=False)

# --- Signal Container ---
class SignalContainer:
    def __init__(self):
        self.clock = 0.0
signals = SignalContainer()

# --- MuJoCo Setup ---
model = mujoco.MjModel.from_xml_path('rodent.xml')
data = mujoco.MjData(model)

# --- Nengo Brain Setup ---
model_brain = nengo.Network(label="Rodent Brain")
with model_brain:
    def clock_func(t): return signals.clock
    def forward_drive_func(t): return button_commands['walk']
    def turn_func(t): return button_commands['turn']
    def step_fl_func(t): return button_commands['step_fl']
    def step_fr_func(t): return button_commands['step_fr']
    def step_bl_func(t): return button_commands['step_bl']
    def step_br_func(t): return button_commands['step_br']

    clock_input = nengo.Node(output=clock_func)
    forward_drive_input = nengo.Node(output=forward_drive_func)
    turn_input = nengo.Node(output=turn_func)
    step_fl_input = nengo.Node(output=step_fl_func)
    step_fr_input = nengo.Node(output=step_fr_func)
    step_bl_input = nengo.Node(output=step_bl_func)
    step_br_input = nengo.Node(output=step_br_func)

    cpg = nengo.Ensemble(n_neurons=200, dimensions=2, radius=1.5)
    nengo.Connection(clock_input, cpg[0])
    nengo.Connection(cpg, cpg, synapse=0.1, transform=[[1, 0.5], [-0.5, 1]])

    motor_outputs = nengo.Node(None, size_in=8)
    combined_neurons = nengo.Ensemble(n_neurons=600, dimensions=8, radius=4)

    nengo.Connection(cpg, combined_neurons[0:2])
    nengo.Connection(turn_input, combined_neurons[2])
    nengo.Connection(forward_drive_input, combined_neurons[3])
    nengo.Connection(step_fl_input, combined_neurons[4])
    nengo.Connection(step_fr_input, combined_neurons[5])
    nengo.Connection(step_bl_input, combined_neurons[6])
    nengo.Connection(step_br_input, combined_neurons[7])

    def motor_control_logic(x):
        rhythm1, rhythm2, turn, drive, stepfl, stepfr, stepbl, stepbr = x
        base_hip = rhythm1
        base_knee = rhythm2
        
        hip_fl, hip_br = base_hip * drive, base_hip * drive
        knee_fl, knee_br = base_knee * drive, base_knee * drive
        hip_fr, hip_bl = -base_hip * drive, -base_hip * drive
        knee_fr, knee_bl = -base_knee * drive, -base_knee * drive

        step_boost = 1.0
        hip_fl += stepfl * step_boost
        hip_fr += stepfr * step_boost
        hip_bl += stepbl * step_boost
        hip_br += stepbr * step_boost

        turn_effect = turn * 1.5
        hip_fl += turn_effect; knee_fl += turn_effect * 0.5
        hip_bl += turn_effect; knee_bl += turn_effect * 0.5
        hip_fr -= turn_effect; knee_fr -= turn_effect * 0.5
        hip_br -= turn_effect; knee_br -= turn_effect * 0.5

        return [hip_fl, knee_fl, hip_fr, knee_fr, hip_bl, knee_bl, hip_br, knee_br]

    nengo.Connection(combined_neurons, motor_outputs, function=motor_control_logic)

    probe_cpg = nengo.Probe(cpg, synapse=0.03)
    probe_motor = nengo.Probe(motor_outputs, synapse=0.03)

sim_brain = nengo.Simulator(model_brain)

flask_thread = threading.Thread(target=run_flask, daemon=True)
flask_thread.start()
time.sleep(2)

try:
    with mujoco.viewer.launch_passive(model, data) as viewer:
        start_time = time.time()
        print("\n--- MuJoCo Simulation Running ---")
        print("Use web interface (http://127.0.0.1:5000) to control.")
        print("Close MuJoCo window when finished to see graphs.")
        print("---------------------------------\n")

        while viewer.is_running():
            current_time = time.time() - start_time
            # Slow down clock slightly for stability
            signals.clock = np.sin(current_time * 5) 

            # REMOVED: No longer forcing forward_drive = 1.0
            # forward_drive is now entirely controlled by button_commands['walk']
            
            sim_brain.step()

            motor_commands = sim_brain.data[probe_motor][-1]
            
            # FIX: Start with a moderate scaling factor for stability.
            # Increase if too weak (e.g., 8.0, 10.0)
            # Decrease if unstable/exploding (e.g., 3.0)
            data.ctrl[:] = motor_commands * 5.0 
            
            mujoco.mj_step(model, data)
            viewer.sync()

except KeyboardInterrupt:
    print("Simulation interrupted.")
finally:
    print("\nSimulation closed. Generating graphs...")
    try:
        if sim_brain.n_steps > 0:
            plt.figure(figsize=(12, 6))
            plt.plot(sim_brain.trange(), sim_brain.data[probe_cpg])
            plt.title("Central Pattern Generator (CPG) Activity")
            plt.xlabel("Time (s)"); plt.ylabel("Neural Activity")
            plt.legend(["Signal 1 (sin)", "Signal 2 (cos)"]); plt.grid(True)

            plt.figure(figsize=(12, 6))
            plt.plot(sim_brain.trange(), sim_brain.data[probe_motor])
            plt.title("Motor Commands (Smoothed)")
            plt.xlabel("Time (s)"); plt.ylabel("Commanded Force")
            plt.legend([f"M{i}" for i in range(8)], loc='upper right', ncol=2)
            plt.grid(True)

            print("Graphs ready. Close graph windows to exit.")
            plt.show()
        else:
            print("No data.")
    except Exception as e:
        print(f"Plotting error: {e}")
    print("Exiting.")