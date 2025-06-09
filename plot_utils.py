import numpy as np
import sympy as sp
import plotly.graph_objects as go
import plotly.figure_factory as ff
from sympy.abc import x, y
import warnings

# Suppress warnings for cleaner output
warnings.filterwarnings('ignore')

def evaluate_expression(expr_str, variables=(x, y)):
    """
    Convert string expression to SymPy expression and create numerical function.
    
    Args:
        expr_str (str): Mathematical expression as string
        variables (tuple): SymPy variables to use
        
    Returns:
        tuple: (sympy_expr, numpy_function)
    """
    try:
        # Parse the expression using SymPy
        expr = sp.sympify(expr_str)
        
        # Create a numerical function using lambdify
        func = sp.lambdify(variables, expr, modules=['numpy'])
        
        return expr, func
    except Exception as e:
        raise ValueError(f"Cannot parse expression '{expr_str}': {str(e)}")

def generate_grid(x_range=(-5, 5), y_range=(-5, 5), resolution=100):
    """
    Generate coordinate grids for plotting.
    
    Args:
        x_range (tuple): Range for x values
        y_range (tuple): Range for y values
        resolution (int): Number of points per axis
        
    Returns:
        tuple: (X, Y) meshgrid arrays
    """
    x_vals = np.linspace(x_range[0], x_range[1], resolution)
    y_vals = np.linspace(y_range[0], y_range[1], resolution)
    X, Y = np.meshgrid(x_vals, y_vals)
    return X, Y

def create_surface_plot(expr_str, x_range=(-5, 5), y_range=(-5, 5), resolution=100):
    """
    Create interactive 3D surface plot.
    
    Args:
        expr_str (str): Mathematical expression
        x_range (tuple): Range for x axis
        y_range (tuple): Range for y axis
        resolution (int): Grid resolution
        
    Returns:
        plotly.graph_objects.Figure: 3D surface plot
    """
    try:
        expr, func = evaluate_expression(expr_str)
        X, Y = generate_grid(x_range, y_range, resolution)
        
        # Calculate Z values, handling potential mathematical errors
        with np.errstate(all='ignore'):
            Z = func(X, Y)
            # Replace inf and nan with None for better plotting
            Z = np.where(np.isfinite(Z), Z, None)
        
        # Create surface plot
        fig = go.Figure(data=[go.Surface(
            z=Z, 
            x=X, 
            y=Y,
            colorscale='Viridis',
            opacity=0.9
        )])
        
        fig.update_layout(
            title=f'3D Surface Plot: f(x,y) = {expr_str}',
            scene=dict(
                xaxis_title='X',
                yaxis_title='Y',
                zaxis_title='f(x,y)',
                camera=dict(
                    eye=dict(x=1.5, y=1.5, z=1.5)
                )
            ),
            width=800,
            height=600
        )
        
        return fig
        
    except Exception as e:
        raise ValueError(f"Error creating surface plot: {str(e)}")

def create_contour_plot(expr_str, x_range=(-5, 5), y_range=(-5, 5), resolution=100):
    """
    Create 2D contour plot showing level curves.
    
    Args:
        expr_str (str): Mathematical expression
        x_range (tuple): Range for x axis
        y_range (tuple): Range for y axis
        resolution (int): Grid resolution
        
    Returns:
        plotly.graph_objects.Figure: Contour plot
    """
    try:
        expr, func = evaluate_expression(expr_str)
        X, Y = generate_grid(x_range, y_range, resolution)
        
        # Calculate Z values
        with np.errstate(all='ignore'):
            Z = func(X, Y)
            Z = np.where(np.isfinite(Z), Z, np.nan)
        
        # Create contour plot
        fig = go.Figure(data=go.Contour(
            z=Z,
            x=np.linspace(x_range[0], x_range[1], resolution),
            y=np.linspace(y_range[0], y_range[1], resolution),
            colorscale='Viridis',
            contours=dict(
                showlabels=True,
                labelfont=dict(size=12, color='white')
            )
        ))
        
        fig.update_layout(
            title=f'Contour Plot: f(x,y) = {expr_str}',
            xaxis_title='X',
            yaxis_title='Y',
            width=800,
            height=600
        )
        
        return fig
        
    except Exception as e:
        raise ValueError(f"Error creating contour plot: {str(e)}")

def create_gradient_field(expr_str, x_range=(-5, 5), y_range=(-5, 5), arrow_density=20):
    """
    Create gradient vector field plot.
    
    Args:
        expr_str (str): Mathematical expression
        x_range (tuple): Range for x axis
        y_range (tuple): Range for y axis
        arrow_density (int): Number of arrows per axis
        
    Returns:
        plotly.graph_objects.Figure: Vector field plot
    """
    try:
        expr, _ = evaluate_expression(expr_str)
        
        # Calculate partial derivatives
        df_dx = sp.diff(expr, x)
        df_dy = sp.diff(expr, y)
        
        # Create numerical functions for gradients
        grad_x_func = sp.lambdify((x, y), df_dx, modules=['numpy'])
        grad_y_func = sp.lambdify((x, y), df_dy, modules=['numpy'])
        
        # Generate coarser grid for vector field
        X, Y = generate_grid(x_range, y_range, arrow_density)
        
        # Calculate gradient components
        with np.errstate(all='ignore'):
            U = grad_x_func(X, Y)
            V = grad_y_func(X, Y)
            
            # Handle inf and nan values
            U = np.where(np.isfinite(U), U, 0)
            V = np.where(np.isfinite(V), V, 0)
            
            # Normalize arrows to prevent overcrowding
            magnitude = np.sqrt(U**2 + V**2)
            max_mag = np.max(magnitude[magnitude > 0]) if np.any(magnitude > 0) else 1
            scale_factor = 0.5 / max_mag if max_mag > 0 else 1
            
            U_scaled = U * scale_factor
            V_scaled = V * scale_factor
        
        # Create vector field using quiver-like approach
        fig = go.Figure()
        
        # Add arrows as line segments
        for i in range(0, arrow_density, 2):  # Skip some arrows for clarity
            for j in range(0, arrow_density, 2):
                x_start = X[i, j]
                y_start = Y[i, j]
                x_end = x_start + U_scaled[i, j]
                y_end = y_start + V_scaled[i, j]
                
                # Add arrow line
                fig.add_trace(go.Scatter(
                    x=[x_start, x_end],
                    y=[y_start, y_end],
                    mode='lines',
                    line=dict(color='blue', width=2),
                    showlegend=False,
                    hoverinfo='skip'
                ))
                
                # Add arrow head (simple triangle)
                if U_scaled[i, j] != 0 or V_scaled[i, j] != 0:
                    arrow_size = 0.1
                    angle = np.arctan2(V_scaled[i, j], U_scaled[i, j])
                    
                    # Arrow head points
                    head_x = [
                        x_end,
                        x_end - arrow_size * np.cos(angle - np.pi/6),
                        x_end - arrow_size * np.cos(angle + np.pi/6),
                        x_end
                    ]
                    head_y = [
                        y_end,
                        y_end - arrow_size * np.sin(angle - np.pi/6),
                        y_end - arrow_size * np.sin(angle + np.pi/6),
                        y_end
                    ]
                    
                    fig.add_trace(go.Scatter(
                        x=head_x,
                        y=head_y,
                        mode='lines',
                        fill='toself',
                        fillcolor='blue',
                        line=dict(color='blue', width=1),
                        showlegend=False,
                        hoverinfo='skip'
                    ))
        
        fig.update_layout(
            title=f'Gradient Vector Field: ∇f = ({df_dx}, {df_dy})',
            xaxis_title='X',
            yaxis_title='Y',
            showlegend=False,
            width=800,
            height=600,
            xaxis=dict(scaleanchor="y", scaleratio=1)
        )
        
        return fig
        
    except Exception as e:
        raise ValueError(f"Error creating gradient field: {str(e)}")

def validate_expression(expr_str):
    """
    Validate mathematical expression for safety and correctness.
    
    Args:
        expr_str (str): Expression to validate
        
    Returns:
        tuple: (is_valid, error_message)
    """
    try:
        # Try to parse with SymPy
        expr = sp.sympify(expr_str)
        
        # Check if expression contains only x and y variables (and constants)
        variables = expr.free_symbols
        allowed_vars = {x, y}
        
        if not variables.issubset(allowed_vars):
            unknown_vars = variables - allowed_vars
            return False, f"Unknown variables: {unknown_vars}. Only 'x' and 'y' are allowed."
        
        # Try to evaluate at a test point
        func = sp.lambdify((x, y), expr, modules=['numpy'])
        test_result = func(1.0, 1.0)
        
        return True, "Valid expression"
        
    except Exception as e:
        return False, f"Invalid expression: {str(e)}"
