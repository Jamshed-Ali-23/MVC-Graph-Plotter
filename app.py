import streamlit as st
import numpy as np
from plot_utils import create_surface_plot, create_contour_plot, create_gradient_field, validate_expression
from nlp_parser import parse_math_query, extract_function_from_query
import os

# Page configuration
st.set_page_config(
    page_title="Multivariable Calculus AI Plotter",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for enhanced styling
st.markdown("""
<style>
    /* Import Google Fonts */
    @import url('https://fonts.googleapis.com/css2?family=Roboto:wght@300;400;500;700&family=Inter:wght@400;500;600;700&display=swap');
    
    /* Global styling */
    .main {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        min-height: 100vh;
    }
    
    /* Header styling */
    .main-header {
        background: linear-gradient(90deg, #4facfe 0%, #00f2fe 100%);
        padding: 2rem;
        border-radius: 15px;
        margin-bottom: 2rem;
        box-shadow: 0 10px 30px rgba(0,0,0,0.2);
        text-align: center;
    }
    
    .main-title {
        color: white;
        font-family: 'Inter', sans-serif;
        font-size: 3rem;
        font-weight: 700;
        margin: 0;
        text-shadow: 2px 2px 4px rgba(0,0,0,0.3);
    }
    
    .subtitle {
        color: #f0f8ff;
        font-family: 'Roboto', sans-serif;
        font-size: 1.2rem;
        margin-top: 0.5rem;
        font-weight: 300;
    }
    
    /* Card styling */
    .feature-card {
        background: rgba(255, 255, 255, 0.95);
        padding: 1.5rem;
        border-radius: 15px;
        margin: 1rem 0;
        box-shadow: 0 8px 25px rgba(0,0,0,0.15);
        backdrop-filter: blur(10px);
        border: 1px solid rgba(255,255,255,0.2);
    }
    
    .input-card {
        background: linear-gradient(135deg, #ffffff 0%, #f8fafc 100%);
        padding: 2rem;
        border-radius: 20px;
        margin: 1rem 0;
        box-shadow: 0 15px 35px rgba(0,0,0,0.1);
        border: 2px solid rgba(79, 172, 254, 0.2);
    }
    
    /* Button styling */
    .stRadio > div {
        background: linear-gradient(45deg, #ff6b6b, #ffa500);
        padding: 1rem;
        border-radius: 10px;
        margin: 1rem 0;
    }
    
    .stRadio > div > div {
        color: white;
        font-weight: 500;
    }
    
    /* Tab styling */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        padding: 0.5rem;
        border-radius: 10px;
    }
    
    .stTabs [data-baseweb="tab"] {
        height: 50px;
        background: rgba(255,255,255,0.2);
        border-radius: 8px;
        color: white;
        font-weight: 600;
        border: none;
    }
    
    .stTabs [aria-selected="true"] {
        background: linear-gradient(45deg, #ff6b6b, #ffa500) !important;
        color: white !important;
    }
    
    /* Sidebar styling */
    .css-1d391kg {
        background: linear-gradient(180deg, #667eea 0%, #764ba2 100%);
    }
    
    /* Success/Error messages */
    .success-box {
        background: linear-gradient(45deg, #56ab2f, #a8e6cf);
        color: white;
        padding: 1rem;
        border-radius: 10px;
        margin: 1rem 0;
        font-weight: 500;
    }
    
    .error-box {
        background: linear-gradient(45deg, #ff416c, #ff4b2b);
        color: white;
        padding: 1rem;
        border-radius: 10px;
        margin: 1rem 0;
        font-weight: 500;
    }
    
    /* Info boxes */
    .info-gradient {
        background: linear-gradient(45deg, #4facfe, #00f2fe);
        color: white;
        padding: 1.5rem;
        border-radius: 15px;
        margin: 1rem 0;
    }
    
    /* Plot container */
    .plot-container {
        background: white;
        padding: 1rem;
        border-radius: 15px;
        box-shadow: 0 10px 30px rgba(0,0,0,0.1);
        margin: 1rem 0;
    }
</style>
""", unsafe_allow_html=True)

# Check if API key is available
has_api_key = bool(os.getenv("OPENAI_API_KEY"))

# Enhanced header with custom styling
st.markdown("""
<div class="main-header">
    <h1 class="main-title">🧠 Multivariable Calculus AI Plotter</h1>
    <p class="subtitle">Transform mathematical expressions into stunning 3D visualizations with AI-powered natural language processing</p>
</div>
""", unsafe_allow_html=True)

# Feature highlights
col1, col2, col3 = st.columns(3)

with col1:
    st.markdown("""
    <div class="feature-card">
        <h3 style="color: #4facfe; text-align: center;">🏔️ 3D Surface Plots</h3>
        <p style="text-align: center;">Interactive 3D visualizations of multivariable functions with full rotation and zoom capabilities</p>
    </div>
    """, unsafe_allow_html=True)

with col2:
    st.markdown("""
    <div class="feature-card">
        <h3 style="color: #667eea; text-align: center;">🗺️ Contour Maps</h3>
        <p style="text-align: center;">Beautiful level curve representations showing function behavior across the domain</p>
    </div>
    """, unsafe_allow_html=True)

with col3:
    st.markdown("""
    <div class="feature-card">
        <h3 style="color: #764ba2; text-align: center;">➡️ Vector Fields</h3>
        <p style="text-align: center;">Gradient field visualizations showing the direction of steepest increase</p>
    </div>
    """, unsafe_allow_html=True)

# Enhanced sidebar with styling
st.sidebar.markdown("""
<div style="background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); padding: 1rem; border-radius: 10px; margin-bottom: 1rem;">
    <h2 style="color: white; text-align: center; margin: 0;">⚙️ Plot Settings</h2>
</div>
""", unsafe_allow_html=True)

# Domain settings
st.sidebar.markdown("**📐 Domain Range**")
col_x, col_y = st.sidebar.columns(2)
with col_x:
    x_min = st.number_input("X Min", value=-5.0, step=0.5, key="x_min")
    x_max = st.number_input("X Max", value=5.0, step=0.5, key="x_max")
with col_y:
    y_min = st.number_input("Y Min", value=-5.0, step=0.5, key="y_min")
    y_max = st.number_input("Y Max", value=5.0, step=0.5, key="y_max")

st.sidebar.markdown("**🎛️ Visualization Quality**")
resolution = st.sidebar.slider("Resolution", min_value=50, max_value=200, value=100, step=10, help="Higher values create smoother plots but take longer to render")
arrow_density = st.sidebar.slider("Vector Field Density", min_value=10, max_value=30, value=15, step=2, help="Number of arrows shown in gradient field")

# API Key status
st.sidebar.markdown("---")
if has_api_key:
    st.sidebar.markdown("""
    <div style="background: linear-gradient(45deg, #56ab2f, #a8e6cf); padding: 1rem; border-radius: 10px; color: white;">
        <strong>✅ AI Ready</strong><br>
        Natural language input enabled
    </div>
    """, unsafe_allow_html=True)
else:
    st.sidebar.markdown("""
    <div style="background: linear-gradient(45deg, #ff6b6b, #ffa500); padding: 1rem; border-radius: 10px; color: white;">
        <strong>⚠️ API Key Needed</strong><br>
        Set OPENAI_API_KEY for AI features
    </div>
    """, unsafe_allow_html=True)

# Input section with enhanced styling
st.markdown("""
<div class="input-card">
    <h2 style="color: #4facfe; text-align: center; margin-bottom: 1rem;">📝 Function Input</h2>
</div>
""", unsafe_allow_html=True)

# Enhanced input method selection
if has_api_key:
    input_options = ["🤖 Natural Language (AI-powered)", "⚡ Direct Mathematical Expression"]
    default_option = 0
else:
    input_options = ["⚡ Direct Mathematical Expression", "🤖 Natural Language (Requires API Key)"]
    default_option = 0

input_method = st.radio(
    "**Choose your input method:**",
    input_options,
    index=default_option,
    key="input_method",
    help="Natural language allows you to describe functions in plain English"
)

# Enhanced input fields with better styling
if "Natural Language" in input_method and has_api_key:
    st.markdown("""
    <div style="background: linear-gradient(45deg, #4facfe, #00f2fe); padding: 1rem; border-radius: 10px; margin: 1rem 0;">
        <h4 style="color: white; margin: 0;">🗣️ Describe your function in plain English</h4>
    </div>
    """, unsafe_allow_html=True)
    
    user_input = st.text_area(
        "",
        placeholder="Try: 'Plot a paraboloid' or 'Show me sine of x times cosine of y' or 'Graph a saddle point function'",
        height=120,
        help="Describe the mathematical function you want to visualize using natural language"
    )
    use_ai = True
    
    # Show some example prompts
    with st.expander("💡 Example Natural Language Prompts"):
        st.markdown("""
        - "Plot x squared plus y squared"
        - "Show me a sine wave in x direction times cosine in y"
        - "Graph the function x cubed minus 3xy squared"
        - "Display a Gaussian bell curve function"
        - "Plot a saddle point at the origin"
        - "Show me an exponential decay function"
        """)

elif "Natural Language" in input_method and not has_api_key:
    st.warning("🔑 Natural language input requires an OpenAI API key. Please set up your API key to use this feature.")
    st.info("For now, please use direct mathematical expression input below.")
    
    user_input = st.text_input(
        "Enter mathematical expression f(x,y):",
        placeholder="e.g., x**2 + y**2, sin(x)*cos(y), exp(-x**2-y**2)",
        help="Enter your function using standard mathematical notation"
    )
    use_ai = False
    
else:
    st.markdown("""
    <div style="background: linear-gradient(45deg, #667eea, #764ba2); padding: 1rem; border-radius: 10px; margin: 1rem 0;">
        <h4 style="color: white; margin: 0;">⚡ Enter Mathematical Expression</h4>
    </div>
    """, unsafe_allow_html=True)
    
    user_input = st.text_input(
        "",
        placeholder="e.g., x**2 + y**2, sin(x)*cos(y), exp(-x**2-y**2)",
        help="Use ** for powers, * for multiplication, and standard math functions"
    )
    use_ai = False
    
    # Show quick reference
    with st.expander("📚 Mathematical Function Reference"):
        col1, col2 = st.columns(2)
        with col1:
            st.markdown("""
            **Basic Operations:**
            - Addition: `+`
            - Subtraction: `-`
            - Multiplication: `*`
            - Division: `/`
            - Power: `**`
            """)
        with col2:
            st.markdown("""
            **Functions:**
            - `sin(x)`, `cos(x)`, `tan(x)`
            - `exp(x)`, `log(x)`, `sqrt(x)`
            - `abs(x)`, `pi`, `e`
            """)

# Process input and generate plots
if user_input:
    try:
        with st.spinner("🔄 Processing your input..."):
            if use_ai:
                # Enhanced AI processing with better feedback
                st.markdown("""
                <div class="info-gradient">
                    <strong>🤖 AI is interpreting your request...</strong><br>
                    Converting natural language to mathematical expression
                </div>
                """, unsafe_allow_html=True)
                
                # Extract and clean the query
                cleaned_query = extract_function_from_query(user_input)
                
                # Parse with AI
                parsed_expression = parse_math_query(cleaned_query)
                
                st.markdown(f"""
                <div class="success-box">
                    <strong>✅ AI Parsed Expression:</strong> <code>{parsed_expression}</code>
                </div>
                """, unsafe_allow_html=True)
                expression = parsed_expression
            else:
                # Use direct input
                expression = user_input
                st.markdown(f"""
                <div class="success-box">
                    <strong>✅ Expression Ready:</strong> <code>{expression}</code>
                </div>
                """, unsafe_allow_html=True)
            
            # Validate the expression
            is_valid, validation_message = validate_expression(expression)
            
            if not is_valid:
                st.markdown(f"""
                <div class="error-box">
                    <strong>❌ Validation Error:</strong> {validation_message}
                </div>
                """, unsafe_allow_html=True)
                st.info("💡 **Tip:** Make sure your expression uses 'x' and 'y' as variables and standard mathematical functions.")
            else:
                st.markdown(f"""
                <div class="success-box">
                    <strong>✅ Validation Passed:</strong> {validation_message}
                </div>
                """, unsafe_allow_html=True)
                
                # Create plot ranges
                x_range = (x_min, x_max)
                y_range = (y_min, y_max)
                
                # Generate plots in enhanced tabs
                tab1, tab2, tab3 = st.tabs(["🏔️ 3D Surface", "🗺️ Contour Plot", "➡️ Gradient Field"])
                
                with tab1:
                    st.markdown("""
                    <div class="plot-container">
                    """, unsafe_allow_html=True)
                    
                    st.markdown("### 🏔️ Interactive 3D Surface Plot")
                    try:
                        with st.spinner("Generating 3D surface..."):
                            surface_fig = create_surface_plot(expression, x_range, y_range, resolution)
                            st.plotly_chart(surface_fig, use_container_width=True)
                        
                        # Enhanced info panel
                        st.markdown(f"""
                        <div style="background: linear-gradient(45deg, #f093fb 0%, #f5576c 100%); padding: 1rem; border-radius: 10px; color: white; margin-top: 1rem;">
                            <strong>📊 Function Details</strong><br>
                            <strong>Function:</strong> f(x,y) = {expression}<br>
                            <strong>Domain:</strong> x ∈ [{x_min}, {x_max}], y ∈ [{y_min}, {y_max}]<br>
                            <strong>Resolution:</strong> {resolution}×{resolution} grid points
                        </div>
                        """, unsafe_allow_html=True)
                    except Exception as e:
                        st.error(f"❌ Error creating surface plot: {str(e)}")
                    
                    st.markdown("</div>", unsafe_allow_html=True)
                
                with tab2:
                    st.markdown("""
                    <div class="plot-container">
                    """, unsafe_allow_html=True)
                    
                    st.markdown("### 🗺️ Contour Plot (Level Curves)")
                    try:
                        with st.spinner("Generating contour plot..."):
                            contour_fig = create_contour_plot(expression, x_range, y_range, resolution)
                            st.plotly_chart(contour_fig, use_container_width=True)
                        
                        st.markdown(f"""
                        <div style="background: linear-gradient(45deg, #4facfe 0%, #00f2fe 100%); padding: 1rem; border-radius: 10px; color: white; margin-top: 1rem;">
                            <strong>🗺️ Contour Details</strong><br>
                            <strong>Function:</strong> f(x,y) = {expression}<br>
                            <strong>Level Curves:</strong> Lines where f(x,y) = constant<br>
                            <strong>Domain:</strong> x ∈ [{x_min}, {x_max}], y ∈ [{y_min}, {y_max}]
                        </div>
                        """, unsafe_allow_html=True)
                    except Exception as e:
                        st.error(f"❌ Error creating contour plot: {str(e)}")
                    
                    st.markdown("</div>", unsafe_allow_html=True)
                
                with tab3:
                    st.markdown("""
                    <div class="plot-container">
                    """, unsafe_allow_html=True)
                    
                    st.markdown("### ➡️ Gradient Vector Field")
                    try:
                        with st.spinner("Computing gradient field..."):
                            gradient_fig = create_gradient_field(expression, x_range, y_range, arrow_density)
                            st.plotly_chart(gradient_fig, use_container_width=True)
                        
                        st.markdown(f"""
                        <div style="background: linear-gradient(45deg, #667eea 0%, #764ba2 100%); padding: 1rem; border-radius: 10px; color: white; margin-top: 1rem;">
                            <strong>➡️ Gradient Details</strong><br>
                            <strong>Gradient Field:</strong> ∇f(x,y) = (∂f/∂x, ∂f/∂y)<br>
                            <strong>Function:</strong> f(x,y) = {expression}<br>
                            <strong>Arrows show:</strong> Direction of steepest increase<br>
                            <strong>Arrow Density:</strong> {arrow_density}×{arrow_density} grid
                        </div>
                        """, unsafe_allow_html=True)
                    except Exception as e:
                        st.error(f"❌ Error creating gradient field: {str(e)}")
                    
                    st.markdown("</div>", unsafe_allow_html=True)
    
    except Exception as e:
        st.markdown(f"""
        <div class="error-box">
            <strong>❌ Processing Error:</strong> {str(e)}
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown("""
        <div style="background: linear-gradient(45deg, #ffecd2 0%, #fcb69f 100%); padding: 1rem; border-radius: 10px; margin: 1rem 0;">
            <strong>💡 Troubleshooting Tips:</strong><br>
            • Make sure your OpenAI API key is set correctly for natural language input<br>
            • Use standard mathematical notation: ** for powers, * for multiplication<br>
            • Supported functions: sin, cos, tan, exp, log, sqrt, abs, etc.<br>
            • Variables must be 'x' and 'y' only
        </div>
        """, unsafe_allow_html=True)

# Quick example functions for easy testing
if not user_input:
    st.markdown("""
    <div style="background: linear-gradient(135deg, #ffecd2 0%, #fcb69f 100%); padding: 1.5rem; border-radius: 15px; margin: 2rem 0;">
        <h3 style="color: #d2691e; text-align: center; margin-bottom: 1rem;">🚀 Try These Example Functions</h3>
    </div>
    """, unsafe_allow_html=True)
    
    # Create clickable example buttons
    col1, col2, col3 = st.columns(3)
    
    with col1:
        if st.button("🌸 Paraboloid", help="Classic bowl shape", use_container_width=True):
            st.session_state.example_func = "x**2 + y**2"
            st.rerun()
        if st.button("📐 Saddle Point", help="Horse saddle shape", use_container_width=True):
            st.session_state.example_func = "x**2 - y**2"
            st.rerun()
    
    with col2:
        if st.button("🌊 Wave Function", help="Sine and cosine waves", use_container_width=True):
            st.session_state.example_func = "sin(x) * cos(y)"
            st.rerun()
        if st.button("🔔 Gaussian Bell", help="Bell curve surface", use_container_width=True):
            st.session_state.example_func = "exp(-(x**2 + y**2))"
            st.rerun()
    
    with col3:
        if st.button("🐒 Monkey Saddle", help="Three-way saddle", use_container_width=True):
            st.session_state.example_func = "x**3 - 3*x*y**2"
            st.rerun()
        if st.button("🏔️ Peaked Surface", help="Sharp mountain peak", use_container_width=True):
            st.session_state.example_func = "exp(-sqrt(x**2 + y**2)) * cos(3*sqrt(x**2 + y**2))"
            st.rerun()

# Check if an example function was selected
if 'example_func' in st.session_state and st.session_state.example_func:
    user_input = st.session_state.example_func
    use_ai = False
    st.session_state.example_func = None  # Reset after use

# Enhanced information section with better styling
with st.expander("📚 Complete Usage Guide & Reference"):
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("""
        ### 🔧 Supported Mathematical Functions
        **Basic Operations:**
        - Addition: `+`
        - Subtraction: `-`
        - Multiplication: `*`
        - Division: `/`
        - Power: `**`
        
        **Trigonometric Functions:**
        - `sin(x)`, `cos(x)`, `tan(x)`
        - `asin(x)`, `acos(x)`, `atan(x)`
        - `sinh(x)`, `cosh(x)`, `tanh(x)`
        
        **Other Functions:**
        - `exp(x)` - Exponential
        - `log(x)` - Natural logarithm
        - `sqrt(x)` - Square root
        - `abs(x)` - Absolute value
        - `pi`, `e` - Mathematical constants
        """)
    
    with col2:
        st.markdown("""
        ### 📝 Example Mathematical Expressions
        **Classic Surfaces:**
        - `x**2 + y**2` - Paraboloid (bowl)
        - `x**2 - y**2` - Hyperbolic paraboloid (saddle)
        - `sqrt(x**2 + y**2)` - Cone
        - `x**3 - 3*x*y**2` - Monkey saddle
        
        **Trigonometric Surfaces:**
        - `sin(x) * cos(y)` - Wave interference
        - `sin(sqrt(x**2 + y**2))` - Ripple pattern
        - `cos(x) + sin(y)` - Crossed waves
        
        **Special Functions:**
        - `exp(-(x**2 + y**2))` - Gaussian bell
        - `1/(1 + x**2 + y**2)` - Inverse distance
        - `x*y` - Hyperbolic surface
        """)
    
    st.markdown("""
    ### 🗣️ Natural Language Examples
    If you have an API key set up, you can use natural language:
    - "Plot x squared plus y squared"
    - "Show me a sine wave in x direction times cosine in y"
    - "Graph a Gaussian bell curve function"
    - "Display a saddle point at the origin"
    - "Create a monkey saddle surface"
    - "Plot an exponential decay function"
    
    ### 📊 Understanding the Plots
    - **3D Surface Plot:** Interactive 3D visualization you can rotate and zoom
    - **Contour Plot:** Shows level curves like a topographic map
    - **Gradient Field:** Arrows show the direction of steepest increase (where the function grows fastest)
    """)

# Enhanced footer with credits and links
st.markdown("---")
st.markdown("""
<div style="background: linear-gradient(90deg, #667eea 0%, #764ba2 100%); padding: 2rem; border-radius: 15px; text-align: center; margin: 2rem 0;">
    <h3 style="color: white; margin-bottom: 1rem;">🧠 Multivariable Calculus AI Plotter</h3>
    <p style="color: #f0f8ff; margin: 0;">
        Built with <strong>Streamlit</strong> • <strong>OpenAI GPT-4</strong> • <strong>SymPy</strong> • <strong>Plotly</strong><br>
        Transforming mathematical expressions into beautiful visualizations
    </p>
</div>
""", unsafe_allow_html=True)
