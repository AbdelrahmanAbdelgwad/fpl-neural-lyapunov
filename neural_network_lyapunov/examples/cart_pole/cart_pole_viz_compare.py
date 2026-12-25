import torch
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import scipy.integrate
import argparse
import os
from matplotlib.patches import Rectangle

# Import your modules
import neural_network_lyapunov.examples.cart_pole.cart_pole as cart_pole
import neural_network_lyapunov.utils as utils
import neural_network_lyapunov.feedback_system as feedback_system
import neural_network_lyapunov.relu_system as relu_system

def load_dynamics_model(dir_path, dt=0.01):
    """Load the ML dynamics model used for training."""
    dynamics_model_path = dir_path + "/data/preprocess/cart_pole_forward_model_3d.pt"
    dynamics_model = torch.load(dynamics_model_path, weights_only=False, map_location='cpu')

    # Create forward system wrapper
    q_equilibrium = torch.tensor([0.0, 0.0], dtype=torch.float64)
    u_equilibrium = torch.tensor([0.0], dtype=torch.float64)
    bound_level = 10
    x_lo = torch.tensor(
        [-1 * bound_level, -np.pi/6 * bound_level, -1 * bound_level, -1 * bound_level],
        dtype=torch.float64
    ) / 100.0
    x_up = torch.tensor(
        [1 * bound_level, np.pi/6 * bound_level, 1 * bound_level, 1 * bound_level],
        dtype=torch.float64
    ) / 100.0
    u_lo = torch.tensor([-30], dtype=torch.float64)
    u_up = torch.tensor([30], dtype=torch.float64)
    
    forward_system = relu_system.ReLUSecondOrderResidueSystemGivenEquilibrium(
        torch.float64,
        x_lo,
        x_up,
        u_lo,
        u_up,
        dynamics_model,
        q_equilibrium,
        u_equilibrium,
        dt,
        network_input_x_indices=[1, 3],
    )
    
    return dynamics_model, forward_system

def load_models(bound_level, use_fpl=False):
    """Load saved models for a specific bound level and training type."""
    dir_path = os.path.dirname(os.path.realpath(__file__))
    suffix = "_fpl" if use_fpl else ""
    
    base_path = dir_path + f"/data/monotonic_bound{bound_level}{suffix}"
    
    # Load controller
    controller_path = base_path + f"/monotonic_bound{bound_level}{suffix}_controller.pt"
    controller_relu = torch.load(controller_path, weights_only=False, map_location='cpu')
    
    # Load Lyapunov
    lyapunov_path = base_path + f"/monotonic_bound{bound_level}{suffix}_lyapunov.pt"
    lyapunov_relu = torch.load(lyapunov_path, weights_only=False, map_location='cpu')
    
    # Load R matrix
    R_path = base_path + f"/monotonic_bound{bound_level}{suffix}_R.pt"
    R = torch.load(R_path, weights_only=False, map_location='cpu')
    
    # Fix for monotonic layer: ensure all module attributes have gradients enabled
    # The monotonic layer has a non-standard implementation that calls reset_parameters()
    # in forward(), which then tries to retain_grad() on tensors
    for module in lyapunov_relu.modules():
        # Enable gradients for all tensor attributes
        for name, attr in module.__dict__.items():
            if isinstance(attr, torch.Tensor):
                attr.requires_grad = True
    
    # Also enable for standard parameters
    for param in lyapunov_relu.parameters():
        param.requires_grad = True
    for param in controller_relu.parameters():
        param.requires_grad = True
    
    # Set models to eval mode
    controller_relu.eval()
    lyapunov_relu.eval()
    
    return controller_relu, lyapunov_relu, R

def compute_lyapunov_value_batch(x_batch, lyapunov_relu, x_equilibrium, V_lambda, R):
    """Compute Lyapunov function value for a batch of states."""
    with torch.no_grad():
        # 
        relu_at_equilibrium = lyapunov_relu(x_equilibrium)
        if len(x_batch.shape) == 1:
            x_batch = x_batch.unsqueeze(0)
        V = lyapunov_relu(x_batch) - relu_at_equilibrium + \
            V_lambda * torch.norm(R @ (x_batch - x_equilibrium).T, p=1, dim=0).unsqueeze(1)
    return V.squeeze()

def simulate_trajectory_analytical_fast(plant, controller_relu, x_equilibrium, u_equilibrium, 
                                        u_lo, u_up, x0, T=10.0, dt=0.01, check_convergence=False):
    """Fast simulation with optional early termination."""
    def dynamics(t, x):
        with torch.no_grad():
            x_torch = torch.tensor(x, dtype=torch.float64)
            u_pre_sat = controller_relu(x_torch) - controller_relu(x_equilibrium) + u_equilibrium
            u = torch.max(torch.min(u_pre_sat, u_up), u_lo).detach().numpy()
            return plant.dynamics(x, u)
    
    if check_convergence:
        # Use event detection for early termination
        def convergence_event(t, x):
            return np.sqrt(x[0]**2 + x[1]**2 + x[2]**2 + x[3]**2) - 1e-3
        convergence_event.terminal = True
        convergence_event.direction = -1
        
        result = scipy.integrate.solve_ivp(
            dynamics, [0, T], x0, method='DOP853', rtol=1e-6, atol=1e-8,
            events=convergence_event, dense_output=False
        )
        converged = len(result.t_events[0]) > 0 if result.t_events else False
        return converged, result.t[-1]
    else:
        t_eval = np.arange(0, T, dt)
        result = scipy.integrate.solve_ivp(
            dynamics, [0, T], x0, t_eval=t_eval, method='RK45', rtol=1e-8
        )
        
        # Compute control inputs
        with torch.no_grad():
            x_torch = torch.tensor(result.y.T, dtype=torch.float64)
            u_pre_sat = controller_relu(x_torch) - controller_relu(x_equilibrium) + u_equilibrium
            controls = torch.max(torch.min(u_pre_sat, u_up), u_lo).numpy().flatten()
        
        return result.t, result.y, controls

def simulate_trajectory_ml_fast(dynamics_model, controller_relu, x_equilibrium, u_equilibrium,
                                  u_lo, u_up, x0, T=10.0, dt=0.01, check_convergence=False):
    """Direct ML simulation using the raw dynamics model like teleop does."""
    num_steps = int(T / dt)
    
    # Get equilibrium accelerations for centering
    with torch.no_grad():
        # Model expects [theta, theta_dot, u] with batch dimension
        x_eq_input = torch.tensor([[x_equilibrium[1].item(), x_equilibrium[3].item(), u_equilibrium.item()]], 
                                  dtype=torch.float64)
        accel_eq = dynamics_model(x_eq_input).squeeze(0).reshape(-1)
    
    if check_convergence:
        x_curr = torch.tensor(x0, dtype=torch.float64)
        with torch.no_grad():
            for step in range(num_steps):
                # Get control
                u_pre_sat = controller_relu(x_curr) - controller_relu(x_equilibrium) + u_equilibrium
                u_sat = torch.max(torch.min(u_pre_sat, u_up), u_lo)
                
                # Model expects [theta, theta_dot, u] with batch dimension
                model_input = torch.tensor([[x_curr[1].item(), x_curr[3].item(), u_sat.item()]], 
                                          dtype=torch.float64)
                accel = dynamics_model(model_input).squeeze(0).reshape(-1) - accel_eq
                
                # Compute v_next using residue dynamics
                # v[n+1] = v[n] + accel * dt
                v_curr = x_curr[2:]  # [x_dot, theta_dot]
                v_next = v_curr + accel * dt
                
                # Compute q_next using midpoint rule (matching ReLUSecondOrderResidueSystemGivenEquilibrium)
                # q[n+1] = q[n] + (v[n] + v[n+1]) * dt / 2
                q_curr = x_curr[:2]  # [x, theta]
                q_next = q_curr + (v_curr + v_next) * dt / 2
                
                # Combine into next state
                x_curr = torch.cat([q_next, v_next])
                
                # Check convergence
                error = torch.sqrt((x_curr**2).sum())
                if error < 1e-3:
                    return True, step * dt
        return False, T
    else:
        t = np.arange(0, T, dt)
        x = np.zeros((4, num_steps))
        u = np.zeros(num_steps)
        x[:, 0] = x0
        
        with torch.no_grad():
            for i in range(num_steps - 1):
                x_curr = torch.tensor(x[:, i], dtype=torch.float64)
                
                # Get control
                u_pre_sat = controller_relu(x_curr) - controller_relu(x_equilibrium) + u_equilibrium
                u_sat = torch.max(torch.min(u_pre_sat, u_up), u_lo)
                u[i] = u_sat.item()
                
                # Model expects [theta, theta_dot, u] with batch dimension
                model_input = torch.tensor([[x_curr[1].item(), x_curr[3].item(), u_sat.item()]], 
                                          dtype=torch.float64)
                accel = dynamics_model(model_input).squeeze(0).reshape(-1) - accel_eq
                
                # Compute v_next using residue dynamics
                v_curr = x_curr[2:]  # [x_dot, theta_dot]
                v_next = v_curr + accel * dt
                
                # Compute q_next using midpoint rule
                q_curr = x_curr[:2]  # [x, theta]
                q_next = q_curr + (v_curr + v_next) * dt / 2
                
                # Store next state
                x[:2, i+1] = q_next.numpy()
                x[2:, i+1] = v_next.numpy()
        
        return t, x, u

def compute_convergence_regions_vectorized(configurations, n_samples, x_lo, x_up,
                                          plant, dynamics_model, x_equilibrium, 
                                          u_equilibrium, u_lo, u_up):
    """Compute convergence regions using vectorized operations where possible."""
    results = {}
    
    # Sample initial conditions - for cart-pole we'll focus on position and angle
    np.random.seed(42)  # For reproducibility
    x_samples = np.random.uniform(x_lo[0].item(), x_up[0].item(), n_samples)
    theta_samples = np.random.uniform(x_lo[1].item(), x_up[1].item(), n_samples)
    # Set velocities to zero for visualization
    x_dot_samples = np.zeros(n_samples)
    theta_dot_samples = np.zeros(n_samples)
    
    for controller, dynamics_type, title in configurations:
        print(f"  Computing {title}...")
        converged = np.zeros(n_samples, dtype=bool)
        
        # Process in batches to show progress
        batch_size = 100
        n_batches = (n_samples + batch_size - 1) // batch_size
        
        for batch_idx in range(n_batches):
            start_idx = batch_idx * batch_size
            end_idx = min((batch_idx + 1) * batch_size, n_samples)
            
            if batch_idx % 10 == 0:
                print(f"    Progress: {batch_idx}/{n_batches} batches")
            
            for i in range(start_idx, end_idx):
                x0 = np.array([x_samples[i], theta_samples[i], 
                              x_dot_samples[i], theta_dot_samples[i]])
                
                try:
                    if dynamics_type == 'Analytical':
                        conv, _ = simulate_trajectory_analytical_fast(
                            plant, controller, x_equilibrium, u_equilibrium,
                            u_lo, u_up, x0, T=100.0, check_convergence=True
                        )
                        converged[i] = conv
                    else:
                        conv, _ = simulate_trajectory_ml_fast(
                            dynamics_model, controller, x_equilibrium, u_equilibrium,
                            u_lo, u_up, x0, T=100.0, dt=0.01, check_convergence=True
                        )
                        converged[i] = conv
                except:
                    converged[i] = False
        
        results[title] = (x_samples, theta_samples, converged)
    
    return results

def create_full_comparison_plots_optimized(bound_level=3, V_lambda=0.6):
    """Optimized version with vectorized operations and scatter plot visualization."""
    
    # Set up the systems
    dtype = torch.float64
    plant = cart_pole.Cart_Pole(dtype)
    dir_path = os.path.dirname(os.path.realpath(__file__))
    dynamics_model, forward_system = load_dynamics_model(dir_path, dt=0.01)
    
    x_equilibrium = torch.tensor([0., 0., 0., 0.], dtype=dtype)
    u_equilibrium = torch.tensor([0], dtype=dtype)
    u_lo = torch.tensor([-30], dtype=dtype)
    u_up = torch.tensor([30], dtype=dtype)
    
    # Load models
    controller_fpl, lyapunov_fpl, R_fpl = load_models(bound_level, use_fpl=True)
    controller_std, lyapunov_std, R_std = load_models(bound_level, use_fpl=False)
    
    # Create figure with subplots
    fig = plt.figure(figsize=(20, 12))
    gs = GridSpec(3, 4, figure=fig, hspace=0.3, wspace=0.3)
    
    # Test initial conditions within the verification region
    x_lo = torch.tensor(
        [-1 * bound_level, -np.pi/6 * bound_level, -1 * bound_level, -1 * bound_level],
        dtype=torch.float64
    ) / 100.0
    x_up = torch.tensor(
        [1 * bound_level, np.pi/6 * bound_level, 1 * bound_level, 1 * bound_level],
        dtype=torch.float64
    ) / 100.0
    
    test_x0s = [
        np.array([x_up[0].item()/3, x_up[1].item()/3, 0., 0.]),  # Top-right corner
        np.array([x_lo[0].item()/3, x_lo[1].item()/3, 0., 0.])   # Bottom-left corner
    ]

    # 1. Phase portraits (x vs theta)
    ax1 = fig.add_subplot(gs[0, 0:2])
    ax2 = fig.add_subplot(gs[0, 2:4])
    
    colors = ['blue', 'green']
    
    for idx, x0 in enumerate(test_x0s):
        # Standard controller
        t_std, y_std, u_std = simulate_trajectory_analytical_fast(
            plant, controller_std, x_equilibrium, u_equilibrium, 
            u_lo, u_up, x0, T=25.0
        )
        ax1.plot(y_std[0], y_std[1], '-', color=colors[idx], 
                label=f'IC{idx+1}', alpha=0.8, linewidth=1.5)
        
        # FPL controller
        t_fpl, y_fpl, u_fpl = simulate_trajectory_analytical_fast(
            plant, controller_fpl, x_equilibrium, u_equilibrium,
            u_lo, u_up, x0, T=25.0
        )
        ax2.plot(y_fpl[0], y_fpl[1], '-', color=colors[idx],
                label=f'IC{idx+1}', alpha=0.8, linewidth=1.5)
    
    ax1.plot(0, 0, 'r*', markersize=12, label='Equilibrium')
    ax1.set_xlabel('x (m)')
    ax1.set_ylabel('θ (rad)')
    ax1.set_title('Standard Controller Trajectories')
    ax1.legend(loc='best', fontsize=8)
    ax1.grid(True, alpha=0.3)
    
    ax2.plot(0, 0, 'r*', markersize=12, label='Equilibrium')
    ax2.set_xlabel('x (m)')
    ax2.set_ylabel('θ (rad)')
    ax2.set_title('FPL Controller Trajectories')
    ax2.legend(loc='best', fontsize=8)
    ax2.grid(True, alpha=0.3)
    
    # 2. Lyapunov function evolution
    ax3 = fig.add_subplot(gs[1, 0])
    x0 = test_x0s[0]
    
    t_std, y_std, _ = simulate_trajectory_analytical_fast(
        plant, controller_std, x_equilibrium, u_equilibrium, u_lo, u_up, x0, T=25.0
    )
    t_fpl, y_fpl, _ = simulate_trajectory_analytical_fast(
        plant, controller_fpl, x_equilibrium, u_equilibrium, u_lo, u_up, x0, T=25.0
    )
    
    # Vectorized Lyapunov computation
    with torch.no_grad():
        V_std = compute_lyapunov_value_batch(
            torch.tensor(y_std.T, dtype=dtype), 
            lyapunov_std, x_equilibrium, V_lambda, R_std
        ).numpy()
        V_fpl = compute_lyapunov_value_batch(
            torch.tensor(y_fpl.T, dtype=dtype),
            lyapunov_fpl, x_equilibrium, V_lambda, R_fpl
        ).numpy()
    
    ax3.semilogy(t_std, V_std, 'b--', label='Standard', linewidth=1.5)
    ax3.semilogy(t_fpl, V_fpl, 'r-', label='FPL', linewidth=1.5)
    ax3.set_xlabel('Time (s)')
    ax3.set_ylabel('V(x)')
    ax3.set_title('Lyapunov Evolution')
    ax3.legend(fontsize=8)
    ax3.grid(True, alpha=0.3)
    
    # 3. Performance metrics
    ax4 = fig.add_subplot(gs[1, 1:3])
    
    metrics_labels = ['Standard', 'FPL']
    settling_times = []
    control_efforts = []
    
    test_x = np.linspace(x_lo[0].item(), x_up[0].item(), 2)
    test_theta = np.linspace(x_lo[1].item(), x_up[1].item(), 2)
    
    for controller, name in [(controller_std, 'Standard'), (controller_fpl, 'FPL')]:
        settling_list = []
        effort_list = []
        
        for x_val in test_x:
            for theta_val in test_theta:
                x0 = np.array([x_val, theta_val, 0., 0.])
                t, y, u = simulate_trajectory_analytical_fast(
                    plant, controller, x_equilibrium, u_equilibrium,
                    u_lo, u_up, x0, T=25.0
                )
                
                errors = np.sqrt(y[0]**2 + y[1]**2 + y[2]**2 + y[3]**2)
                settling_idx = np.where(errors < 0.01)[0]
                settling_time = t[settling_idx[0]] if len(settling_idx) > 0 else 10.0
                settling_list.append(settling_time)
                effort_list.append(scipy.integrate.trapezoid(np.abs(u), t))
        
        settling_times.append(np.mean(settling_list))
        control_efforts.append(np.mean(effort_list))
    
    x_pos = np.arange(len(metrics_labels))
    width = 0.35
    
    ax4.bar(x_pos - width/2, settling_times, width, label='Settling Time (s)', alpha=0.7)
    ax4.bar(x_pos + width/2, control_efforts, width, label='Control Effort', alpha=0.7)
    ax4.set_xlabel('Controller')
    ax4.set_ylabel('Metric Value')
    ax4.set_title('Performance Metrics')
    ax4.set_xticks(x_pos)
    ax4.set_xticklabels(metrics_labels)
    ax4.legend()
    ax4.grid(True, alpha=0.3, axis='y')
    
    # 4. Control effort over time
    ax5 = fig.add_subplot(gs[1, 3])
    x0 = test_x0s[0]
    
    t_std, y_std, u_std = simulate_trajectory_analytical_fast(
        plant, controller_std, x_equilibrium, u_equilibrium, u_lo, u_up, x0, T=25.0
    )
    t_fpl, y_fpl, u_fpl = simulate_trajectory_analytical_fast(
        plant, controller_fpl, x_equilibrium, u_equilibrium, u_lo, u_up, x0, T=25.0
    )
    
    ax5.plot(t_std, u_std, 'b--', label='Standard', linewidth=1.5)
    ax5.plot(t_fpl, u_fpl, 'r-', label='FPL', linewidth=1.5)
    ax5.set_xlabel('Time (s)')
    ax5.set_ylabel('Control Input')
    ax5.set_title('Control Effort')
    ax5.legend(fontsize=8)
    ax5.grid(True, alpha=0.3)
    
    # 5. Convergence regions with scatter plot (x-theta plane)
    print("Computing convergence regions...")
    axes_conv = [fig.add_subplot(gs[2, i]) for i in range(4)]
    
    # Define test region
    x_lo_test = torch.tensor(
        [-1.5 * bound_level, -np.pi/6 * 1.5 * bound_level, -1.5 * bound_level, -1.5 * bound_level],
        dtype=torch.float64
    ) / 100.0
    x_up_test = torch.tensor(
        [1.5 * bound_level, np.pi/6 * 1.5 * bound_level, 1.5 * bound_level, 1.5 * bound_level],
        dtype=torch.float64
    ) / 100.0
    
    # Number of samples
    n_samples = 500  # Fixed for consistency

    configurations = [
        (controller_std, 'Analytical', 'Std-Analytical'),
        (controller_std, 'ML', 'Std-ML'), 
        (controller_fpl, 'Analytical', 'FPL-Analytical'),
        (controller_fpl, 'ML', 'FPL-ML')
    ]
    
    # Compute convergence regions
    results = compute_convergence_regions_vectorized(
        configurations, n_samples, x_lo_test, x_up_test,
        plant, dynamics_model, x_equilibrium, 
        u_equilibrium, u_lo, u_up
    )
    
    # Plot scatter points
    for ax_idx, (_, _, title) in enumerate(configurations):
        x_vals, theta_vals, converged = results[title]
        
        # Create scatter plot
        mask_conv = converged
        mask_not_conv = ~converged
        
        # Plot points
        ax = axes_conv[ax_idx]
        ax.scatter(x_vals[mask_not_conv], theta_vals[mask_not_conv], 
                  c='red', s=10, alpha=0.7, edgecolors='none', label='Does not converge')
        ax.scatter(x_vals[mask_conv], theta_vals[mask_conv], 
                  c='green', s=10, alpha=0.7, edgecolors='none', label='Converges')
        
        # Add equilibrium point
        ax.plot(0, 0, 'b*', markersize=10, zorder=5)
        
        # Add verification region box
        rect_width = (x_up[0] - x_lo[0]).item()
        rect_height = (x_up[1] - x_lo[1]).item()
        rect = Rectangle((x_lo[0].item(), x_lo[1].item()), 
                        rect_width, rect_height, 
                        linewidth=2, edgecolor='black', facecolor='none', 
                        zorder=4, linestyle='--', label='Verification region')
        ax.add_patch(rect)
        
        ax.set_xlabel('x (m)')
        ax.set_ylabel('θ (rad)')
        ax.set_title(f'{title}')
        ax.set_xlim(x_lo_test[0].item(), x_up_test[0].item())
        ax.set_ylim(x_lo_test[1].item(), x_up_test[1].item())
        ax.grid(True, alpha=0.3)
        ax.set_aspect('auto')
        
        # Add legend for first plot only
        if ax_idx == 0:
            ax.legend(loc='upper right', fontsize=7)
    
    # Add convergence statistics
    print("\nConvergence Statistics:")
    for title in results.keys():
        _, _, converged = results[title]
        conv_rate = np.mean(converged) * 100
        print(f"  {title}: {conv_rate:.1f}% convergence rate")
    
    fig.suptitle(f'Cart-Pole Controller Comparison (Bound Level {bound_level})', 
                fontsize=16, fontweight='bold')
    
    plt.tight_layout()
    return fig



if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Visualize and compare cart-pole controllers')
    parser.add_argument('--bound_level', type=int, default=3, 
                       help='Bound level of the trained controllers')
    parser.add_argument('--save_figs', action='store_true',
                       help='Save figures to files')
    args = parser.parse_args()
    
    # Use optimized version
    fig = create_full_comparison_plots_optimized(bound_level=args.bound_level)
    
    if args.save_figs:
        fig.savefig(f'cart_pole_comparison_optimized_bound{args.bound_level}.png', dpi=300, bbox_inches='tight')
        print(f"\nSaved to cart_pole_comparison_optimized_bound{args.bound_level}.png")
    
    plt.show()