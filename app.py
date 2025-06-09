import streamlit as st
import numpy as np
from plot_utils import create_surface_plot, create_contour_plot, create_gradient_field, validate_expression
from nlp_parser import parse_math_query, extract_function_from_query

# Page configuration
st.set_page_config(
    page_title="Multivariable Calculus AI Plotter",
    page_icon="📊",
    layout="wide"
)

# Main title and description
st.title("🧠 Multivariable Calculus AI Plotter")
st.markdown("""
**An AI-powered tool for visualizing multivariable calculus functions**

Enter a mathematical expression or describe it in natural language, and see:
- 3D Surface Plot
- Contour Plot (Level Curves)  
- Gradient Vector Field

*Examples:* "x^2 + y^2", "sin(x) * cos(y)", "Plot the function x squared minus y cubed"
""")

# Sidebar for plot settings
st.sidebar.header("Plot Settings")
x_min = st.sidebar.number_input("X Min", value=-5.0, step=0.5)
x_max = st.sidebar.number_input("X Max", value=5.0, step=0.5)
y_min = st.sidebar.number_input("Y Min", value=-5.0, step=0.5)
y_max = st.sidebar.number_input("Y Max", value=5.0, step=0.5)
resolution = st.sidebar.slider("Resolution", min_value=50, max_value=200, value=100, step=10)
arrow_density = st.sidebar.slider("Vector Field Density", min_value=10, max_value=30, value=15, step=2)

# Input section
st.header("📝 Function Input")

# Create two input methods
input_method = st.radio(
    "Choose input method:",
    ["Natural Language (AI-powered)", "Direct Mathematical Expression"],
    key="input_method"
)

if input_method == "Natural Language (AI-powered)":
    user_input = st.text_area(
        "Describe the function you want to plot:",
        placeholder="e.g., 'Plot a paraboloid', 'Show me sine of x times cosine of y', 'Graph x squared plus y squared'",
        height=100
    )
    use_ai = True
else:
    user_input = st.text_input(
        "Enter mathematical expression f(x,y):",
        placeholder="e.g., x**2 + y**2, sin(x)*cos(y), exp(-x**2-y**2)",
    )
    use_ai = False

# Process input and generate plots
if user_input:
    try:
        with st.spinner("Processing your input..."):
            if use_ai:
                # Use AI to parse natural language
                st.info("🤖 AI is interpreting your request...")
                
                # Extract and clean the query
                cleaned_query = extract_function_from_query(user_input)
                
                # Parse with AI
                parsed_expression = parse_math_query(cleaned_query)
                
                st.success(f"✅ **AI Parsed Expression:** `{parsed_expression}`")
                expression = parsed_expression
            else:
                # Use direct input
                expression = user_input
                st.success(f"✅ **Expression:** `{expression}`")
            
            # Validate the expression
            is_valid, validation_message = validate_expression(expression)
            
            if not is_valid:
                st.error(f"❌ **Validation Error:** {validation_message}")
                st.info("💡 **Tip:** Make sure your expression uses 'x' and 'y' as variables and standard mathematical functions.")
            else:
                st.success(f"✅ **Validation:** {validation_message}")
                
                # Create plot ranges
                x_range = (x_min, x_max)
                y_range = (y_min, y_max)
                
                # Generate plots in tabs
                tab1, tab2, tab3 = st.tabs(["🏔️ 3D Surface", "🗺️ Contour Plot", "➡️ Gradient Field"])
                
                with tab1:
                    st.subheader("3D Surface Plot")
                    try:
                        surface_fig = create_surface_plot(expression, x_range, y_range, resolution)
                        st.plotly_chart(surface_fig, use_container_width=True)
                        
                        st.markdown(f"""
                        **Function:** `f(x,y) = {expression}`  
                        **Domain:** x ∈ [{x_min}, {x_max}], y ∈ [{y_min}, {y_max}]  
                        **Resolution:** {resolution}×{resolution} grid points
                        """)
                    except Exception as e:
                        st.error(f"❌ Error creating surface plot: {str(e)}")
                
                with tab2:
                    st.subheader("Contour Plot (Level Curves)")
                    try:
                        contour_fig = create_contour_plot(expression, x_range, y_range, resolution)
                        st.plotly_chart(contour_fig, use_container_width=True)
                        
                        st.markdown(f"""
                        **Function:** `f(x,y) = {expression}`  
                        **Level Curves:** Lines where f(x,y) = constant  
                        **Domain:** x ∈ [{x_min}, {x_max}], y ∈ [{y_min}, {y_max}]
                        """)
                    except Exception as e:
                        st.error(f"❌ Error creating contour plot: {str(e)}")
                
                with tab3:
                    st.subheader("Gradient Vector Field")
                    try:
                        gradient_fig = create_gradient_field(expression, x_range, y_range, arrow_density)
                        st.plotly_chart(gradient_fig, use_container_width=True)
                        
                        st.markdown(f"""
                        **Gradient Field:** ∇f(x,y) = (∂f/∂x, ∂f/∂y)  
                        **Function:** `f(x,y) = {expression}`  
                        **Arrows show:** Direction of steepest increase  
                        **Arrow Density:** {arrow_density}×{arrow_density} grid
                        """)
                    except Exception as e:
                        st.error(f"❌ Error creating gradient field: {str(e)}")
    
    except Exception as e:
        st.error(f"❌ **Error:** {str(e)}")
        st.info("💡 **Troubleshooting Tips:**")
        st.markdown("""
        - Make sure your OpenAI API key is set correctly if using natural language input
        - Use standard mathematical notation: `**` for powers, `*` for multiplication
        - Supported functions: sin, cos, tan, exp, log, sqrt, abs, etc.
        - Variables must be 'x' and 'y' only
        """)

# Information section
with st.expander("ℹ️ Usage Information"):
    st.markdown("""
    ### Supported Mathematical Functions
    - **Basic Operations:** `+`, `-`, `*`, `/`, `**` (power)
    - **Trigonometric:** `sin(x)`, `cos(x)`, `tan(x)`, etc.
    - **Exponential/Logarithmic:** `exp(x)`, `log(x)`, `sqrt(x)`
    - **Constants:** `pi`, `e`
    
    ### Example Expressions
    - `x**2 + y**2` - Paraboloid
    - `sin(x) * cos(y)` - Sinusoidal surface
    - `exp(-(x**2 + y**2))` - Gaussian function
    - `x**3 - 3*x*y**2` - Monkey saddle
    - `log(x**2 + y**2)` - Logarithmic surface
    
    ### Natural Language Examples
    - "Plot x squared plus y squared"
    - "Show me a sine wave in x times cosine wave in y"
    - "Graph the Gaussian function"
    - "Display a saddle point function"
    
    ### Plot Types
    - **3D Surface:** Shows the function as a 3D surface
    - **Contour Plot:** Shows level curves (like a topographic map)
    - **Gradient Field:** Shows arrows pointing in direction of steepest increase
    """)

# Footer
st.markdown("---")
st.markdown("*Built with Streamlit, OpenAI, SymPy, and Plotly*")
