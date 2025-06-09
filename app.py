import streamlit as st
import numpy as np
from plot_utils import create_surface_plot, create_contour_plot, create_gradient_field, validate_expression
from nlp_parser import parse_math_query, extract_function_from_query

# Page configuration
st.set_page_config(
    page_title="Multivariable Calculus AI Plotter",
    page_icon="🧮",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for enhanced styling
st.markdown("""
<style>
    /* Import Google Fonts */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
    
    /* Global styling */
    .stApp {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        font-family: 'Inter', sans-serif;
    }
    
    /* Main container */
    .main-container {
        background: rgba(255, 255, 255, 0.95);
        border-radius: 20px;
        padding: 2rem;
        margin: 1rem;
        box-shadow: 0 20px 40px rgba(0, 0, 0, 0.1);
        backdrop-filter: blur(10px);
    }
    
    /* Header styling */
    .header-container {
        text-align: center;
        background: linear-gradient(135deg, #667eea, #764ba2);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
        margin-bottom: 2rem;
    }
    
    .main-title {
        font-size: 3.5rem;
        font-weight: 700;
        margin-bottom: 0.5rem;
        text-shadow: 2px 2px 4px rgba(0,0,0,0.1);
    }
    
    .subtitle {
        font-size: 1.2rem;
        color: #6c757d;
        font-weight: 400;
        margin-bottom: 1rem;
    }
    
    /* Feature cards */
    .feature-card {
        background: linear-gradient(145deg, #f8f9fa, #e9ecef);
        border-radius: 15px;
        padding: 1.5rem;
        margin: 1rem 0;
        box-shadow: 0 8px 16px rgba(0, 0, 0, 0.1);
        border-left: 4px solid #667eea;
        transition: transform 0.3s ease, box-shadow 0.3s ease;
    }
    
    .feature-card:hover {
        transform: translateY(-5px);
        box-shadow: 0 12px 24px rgba(0, 0, 0, 0.15);
    }
    
    /* Input section styling */
    .input-section {
        background: linear-gradient(145deg, #ffffff, #f8f9fa);
        border-radius: 15px;
        padding: 2rem;
        margin: 1.5rem 0;
        box-shadow: 0 8px 16px rgba(0, 0, 0, 0.1);
        border: 2px solid #e9ecef;
    }
    
    /* Button styling */
    .stButton > button {
        background: linear-gradient(135deg, #667eea, #764ba2);
        color: white;
        border: none;
        border-radius: 25px;
        padding: 0.75rem 2rem;
        font-weight: 600;
        font-size: 1rem;
        transition: all 0.3s ease;
        box-shadow: 0 4px 8px rgba(102, 126, 234, 0.3);
    }
    
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 12px rgba(102, 126, 234, 0.4);
    }
    
    /* Tab styling */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
        background: #f8f9fa;
        border-radius: 15px;
        padding: 0.5rem;
    }
    
    .stTabs [data-baseweb="tab"] {
        background: white;
        border-radius: 10px;
        color: #495057;
        font-weight: 500;
        padding: 0.75rem 1.5rem;
        transition: all 0.3s ease;
    }
    
    .stTabs [aria-selected="true"] {
        background: linear-gradient(135deg, #667eea, #764ba2);
        color: white;
        box-shadow: 0 4px 8px rgba(102, 126, 234, 0.3);
    }
    
    /* Sidebar styling */
    .sidebar .block-container {
        background: rgba(255, 255, 255, 0.95);
        border-radius: 15px;
        padding: 1.5rem;
        margin: 1rem;
        box-shadow: 0 8px 16px rgba(0, 0, 0, 0.1);
    }
    
    /* Success/error message styling */
    .stSuccess {
        background: linear-gradient(135deg, #d4edda, #c3e6cb);
        border: 2px solid #28a745;
        border-radius: 10px;
        padding: 1rem;
        color: #155724;
    }
    
    .stError {
        background: linear-gradient(135deg, #f8d7da, #f5c6cb);
        border: 2px solid #dc3545;
        border-radius: 10px;
        padding: 1rem;
        color: #721c24;
    }
    
    .stInfo {
        background: linear-gradient(135deg, #d1ecf1, #bee5eb);
        border: 2px solid #17a2b8;
        border-radius: 10px;
        padding: 1rem;
        color: #0c5460;
    }
    
    /* Plot container styling */
    .plot-container {
        background: white;
        border-radius: 15px;
        padding: 1rem;
        margin: 1rem 0;
        box-shadow: 0 8px 16px rgba(0, 0, 0, 0.1);
    }
    
    /* Animation classes */
    .fade-in {
        animation: fadeIn 0.8s ease-in;
    }
    
    @keyframes fadeIn {
        from { opacity: 0; transform: translateY(20px); }
        to { opacity: 1; transform: translateY(0); }
    }
    
    .pulse {
        animation: pulse 2s infinite;
    }
    
    @keyframes pulse {
        0% { transform: scale(1); }
        50% { transform: scale(1.05); }
        100% { transform: scale(1); }
    }
    
    /* Number input styling */
    .stNumberInput > div > div > input {
        border-radius: 10px;
        border: 2px solid #e9ecef;
        transition: border-color 0.3s ease;
    }
    
    .stNumberInput > div > div > input:focus {
        border-color: #667eea;
        box-shadow: 0 0 0 2px rgba(102, 126, 234, 0.2);
    }
    
    /* Slider styling */
    .stSlider > div > div > div > div {
        background: linear-gradient(135deg, #667eea, #764ba2);
    }
    
    /* Text input styling */
    .stTextInput > div > div > input,
    .stTextArea > div > div > textarea {
        border-radius: 10px;
        border: 2px solid #e9ecef;
        transition: border-color 0.3s ease;
    }
    
    .stTextInput > div > div > input:focus,
    .stTextArea > div > div > textarea:focus {
        border-color: #667eea;
        box-shadow: 0 0 0 2px rgba(102, 126, 234, 0.2);
    }
</style>
""", unsafe_allow_html=True)

# Hero section with enhanced styling
st.markdown("""
<div class="header-container fade-in">
    <h1 class="main-title">🧮 Multivariable Calculus AI Plotter</h1>
    <p class="subtitle">Transform mathematical expressions into stunning visualizations with AI-powered natural language processing</p>
</div>
""", unsafe_allow_html=True)

# Feature showcase cards
col1, col2, col3 = st.columns(3)

with col1:
    st.markdown("""
    <div class="feature-card fade-in">
        <h3>🏔️ 3D Surface Plots</h3>
        <p>Interactive 3D visualizations that you can rotate, zoom, and explore from every angle</p>
    </div>
    """, unsafe_allow_html=True)

with col2:
    st.markdown("""
    <div class="feature-card fade-in">
        <h3>🗺️ Contour Maps</h3>
        <p>Beautiful level curves showing constant values across the function domain</p>
    </div>
    """, unsafe_allow_html=True)

with col3:
    st.markdown("""
    <div class="feature-card fade-in">
        <h3>➡️ Vector Fields</h3>
        <p>Gradient visualizations showing the direction of steepest function increase</p>
    </div>
    """, unsafe_allow_html=True)

# Enhanced sidebar with modern styling
st.sidebar.markdown("""
<div style="text-align: center; padding: 1rem; background: linear-gradient(135deg, #667eea, #764ba2); border-radius: 15px; margin-bottom: 1rem;">
    <h2 style="color: white; margin: 0;">⚙️ Plot Settings</h2>
    <p style="color: rgba(255,255,255,0.8); margin: 0.5rem 0 0 0;">Customize your visualization</p>
</div>
""", unsafe_allow_html=True)

st.sidebar.markdown("### 📏 Domain Range")
col_x, col_y = st.sidebar.columns(2)
with col_x:
    x_min = st.number_input("X Min", value=-5.0, step=0.5, key="x_min")
    x_max = st.number_input("X Max", value=5.0, step=0.5, key="x_max")
with col_y:
    y_min = st.number_input("Y Min", value=-5.0, step=0.5, key="y_min")
    y_max = st.number_input("Y Max", value=5.0, step=0.5, key="y_max")

st.sidebar.markdown("### 🎯 Quality Settings")
resolution = st.sidebar.slider("Resolution", min_value=50, max_value=200, value=100, step=10, 
                               help="Higher values create smoother plots but take longer to render")
arrow_density = st.sidebar.slider("Vector Field Density", min_value=10, max_value=30, value=15, step=2,
                                 help="Number of arrows per axis in gradient field")

# Quick preset buttons
st.sidebar.markdown("### 🚀 Quick Presets")
preset_col1, preset_col2 = st.sidebar.columns(2)
with preset_col1:
    if st.button("🔍 Zoom In", key="zoom_in"):
        st.session_state.x_min = -2.0
        st.session_state.x_max = 2.0
        st.session_state.y_min = -2.0
        st.session_state.y_max = 2.0
        st.rerun()
with preset_col2:
    if st.button("🔭 Zoom Out", key="zoom_out"):
        st.session_state.x_min = -10.0
        st.session_state.x_max = 10.0
        st.session_state.y_min = -10.0
        st.session_state.y_max = 10.0
        st.rerun()

# Enhanced input section with modern design
st.markdown("""
<div class="input-section fade-in">
    <h2 style="text-align: center; color: #495057; margin-bottom: 1.5rem;">📝 Function Input</h2>
    <p style="text-align: center; color: #6c757d; margin-bottom: 2rem;">Choose how you want to describe your mathematical function</p>
</div>
""", unsafe_allow_html=True)

# Create enhanced input method selection
st.markdown("### 🎯 Input Method")
input_method = st.radio(
    "",
    ["🤖 Natural Language (AI-powered)", "📐 Direct Mathematical Expression"],
    key="input_method",
    horizontal=True
)

# Add example functions carousel
st.markdown("### 💡 Popular Functions")
example_col1, example_col2, example_col3, example_col4 = st.columns(4)

with example_col1:
    if st.button("🌊 Sine Wave", help="sin(x) * cos(y)"):
        st.session_state.example_func = "sin(x) * cos(y)"
with example_col2:
    if st.button("🗻 Paraboloid", help="x^2 + y^2"):
        st.session_state.example_func = "x**2 + y**2"
with example_col3:
    if st.button("🔔 Gaussian", help="exp(-(x^2 + y^2))"):
        st.session_state.example_func = "exp(-(x**2 + y**2))"
with example_col4:
    if st.button("🎪 Saddle", help="x^2 - y^2"):
        st.session_state.example_func = "x**2 - y**2"

# Enhanced input fields with better styling
if input_method == "🤖 Natural Language (AI-powered)":
    st.markdown("### 🗣️ Describe Your Function")
    user_input = st.text_area(
        "",
        placeholder="e.g., 'Plot a paraboloid', 'Show me sine of x times cosine of y', 'Graph x squared plus y squared'",
        height=120,
        help="Describe the mathematical function in plain English"
    )
    use_ai = True
    
    # Add AI status indicator
    if user_input:
        st.markdown("""
        <div style="background: linear-gradient(135deg, #e3f2fd, #bbdefb); border-radius: 10px; padding: 1rem; margin: 1rem 0;">
            <p style="margin: 0; color: #1565c0;">🤖 AI will interpret your description and convert it to mathematical notation</p>
        </div>
        """, unsafe_allow_html=True)
else:
    st.markdown("### 🔢 Mathematical Expression")
    default_value = st.session_state.get('example_func', '')
    user_input = st.text_input(
        "",
        value=default_value,
        placeholder="e.g., x**2 + y**2, sin(x)*cos(y), exp(-x**2-y**2)",
        help="Enter the function using standard mathematical notation"
    )
    use_ai = False
    
    # Add syntax helper
    if user_input:
        st.markdown("""
        <div style="background: linear-gradient(135deg, #f3e5f5, #e1bee7); border-radius: 10px; padding: 1rem; margin: 1rem 0;">
            <p style="margin: 0; color: #7b1fa2;">📐 Use ** for powers, * for multiplication, and standard function names</p>
        </div>
        """, unsafe_allow_html=True)

# Process input and generate plots with enhanced loading animation
if user_input:
    try:
        # Add loading animation
        with st.spinner("🚀 Processing your mathematical function..."):
            if use_ai:
                # Use AI to parse natural language with enhanced feedback
                st.markdown("""
                <div style="background: linear-gradient(135deg, #fff3e0, #ffe0b2); border-radius: 10px; padding: 1rem; margin: 1rem 0; border-left: 4px solid #ff9800;">
                    <p style="margin: 0; color: #ef6c00;">🤖 AI is interpreting your natural language request...</p>
                </div>
                """, unsafe_allow_html=True)
                
                # Extract and clean the query
                cleaned_query = extract_function_from_query(user_input)
                
                # Parse with AI
                parsed_expression = parse_math_query(cleaned_query)
                
                st.markdown(f"""
                <div style="background: linear-gradient(135deg, #e8f5e8, #c8e6c9); border-radius: 10px; padding: 1rem; margin: 1rem 0; border-left: 4px solid #4caf50;">
                    <p style="margin: 0; color: #2e7d32;"><strong>✅ AI Parsed Expression:</strong> <code style="background: rgba(46, 125, 50, 0.1); padding: 0.2rem 0.5rem; border-radius: 5px;">{parsed_expression}</code></p>
                </div>
                """, unsafe_allow_html=True)
                expression = parsed_expression
            else:
                # Use direct input with confirmation
                expression = user_input
                st.markdown(f"""
                <div style="background: linear-gradient(135deg, #e8f5e8, #c8e6c9); border-radius: 10px; padding: 1rem; margin: 1rem 0; border-left: 4px solid #4caf50;">
                    <p style="margin: 0; color: #2e7d32;"><strong>✅ Expression:</strong> <code style="background: rgba(46, 125, 50, 0.1); padding: 0.2rem 0.5rem; border-radius: 5px;">{expression}</code></p>
                </div>
                """, unsafe_allow_html=True)
            
            # Validate the expression with enhanced feedback
            is_valid, validation_message = validate_expression(expression)
            
            if not is_valid:
                st.markdown(f"""
                <div style="background: linear-gradient(135deg, #ffebee, #ffcdd2); border-radius: 10px; padding: 1rem; margin: 1rem 0; border-left: 4px solid #f44336;">
                    <p style="margin: 0; color: #c62828;"><strong>❌ Validation Error:</strong> {validation_message}</p>
                    <p style="margin: 0.5rem 0 0 0; color: #d32f2f; font-size: 0.9rem;">💡 <strong>Tip:</strong> Make sure your expression uses 'x' and 'y' as variables and standard mathematical functions.</p>
                </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div style="background: linear-gradient(135deg, #e8f5e8, #c8e6c9); border-radius: 10px; padding: 1rem; margin: 1rem 0; border-left: 4px solid #4caf50;">
                    <p style="margin: 0; color: #2e7d32;"><strong>✅ Validation:</strong> {validation_message}</p>
                </div>
                """, unsafe_allow_html=True)
                
                # Create plot ranges
                x_range = (x_min, x_max)
                y_range = (y_min, y_max)
                
                # Enhanced plot section header
                st.markdown("""
                <div style="text-align: center; padding: 2rem 0 1rem 0;">
                    <h2 style="background: linear-gradient(135deg, #667eea, #764ba2); -webkit-background-clip: text; -webkit-text-fill-color: transparent; background-clip: text; font-size: 2rem; margin: 0;">
                        📊 Interactive Visualizations
                    </h2>
                    <p style="color: #6c757d; margin: 0.5rem 0 0 0;">Explore your function from multiple perspectives</p>
                </div>
                """, unsafe_allow_html=True)
                
                # Generate plots in enhanced tabs
                tab1, tab2, tab3 = st.tabs(["🏔️ 3D Surface", "🗺️ Contour Plot", "➡️ Gradient Field"])
                
                with tab1:
                    st.markdown("""
                    <div class="plot-container fade-in">
                        <h3 style="text-align: center; color: #495057; margin-bottom: 1rem;">🏔️ 3D Surface Visualization</h3>
                    </div>
                    """, unsafe_allow_html=True)
                    try:
                        surface_fig = create_surface_plot(expression, x_range, y_range, resolution)
                        st.plotly_chart(surface_fig, use_container_width=True)
                        
                        # Enhanced info card
                        st.markdown(f"""
                        <div style="background: linear-gradient(145deg, #f8f9fa, #e9ecef); border-radius: 10px; padding: 1.5rem; margin: 1rem 0; border-left: 4px solid #667eea;">
                            <h4 style="margin: 0 0 1rem 0; color: #495057;">📊 Plot Information</h4>
                            <p style="margin: 0.5rem 0;"><strong>Function:</strong> <code>f(x,y) = {expression}</code></p>
                            <p style="margin: 0.5rem 0;"><strong>Domain:</strong> x ∈ [{x_min}, {x_max}], y ∈ [{y_min}, {y_max}]</p>
                            <p style="margin: 0.5rem 0;"><strong>Resolution:</strong> {resolution}×{resolution} grid points</p>
                            <p style="margin: 0.5rem 0 0 0; font-style: italic; color: #6c757d;">💡 Use mouse to rotate, zoom, and explore the 3D surface</p>
                        </div>
                        """, unsafe_allow_html=True)
                    except Exception as e:
                        st.markdown(f"""
                        <div style="background: linear-gradient(135deg, #ffebee, #ffcdd2); border-radius: 10px; padding: 1rem; margin: 1rem 0; border-left: 4px solid #f44336;">
                            <p style="margin: 0; color: #c62828;"><strong>❌ Error creating surface plot:</strong> {str(e)}</p>
                        </div>
                        """, unsafe_allow_html=True)
                
                with tab2:
                    st.markdown("""
                    <div class="plot-container fade-in">
                        <h3 style="text-align: center; color: #495057; margin-bottom: 1rem;">🗺️ Contour Map Visualization</h3>
                    </div>
                    """, unsafe_allow_html=True)
                    try:
                        contour_fig = create_contour_plot(expression, x_range, y_range, resolution)
                        st.plotly_chart(contour_fig, use_container_width=True)
                        
                        st.markdown(f"""
                        <div style="background: linear-gradient(145deg, #f8f9fa, #e9ecef); border-radius: 10px; padding: 1.5rem; margin: 1rem 0; border-left: 4px solid #28a745;">
                            <h4 style="margin: 0 0 1rem 0; color: #495057;">🗺️ Contour Information</h4>
                            <p style="margin: 0.5rem 0;"><strong>Function:</strong> <code>f(x,y) = {expression}</code></p>
                            <p style="margin: 0.5rem 0;"><strong>Level Curves:</strong> Lines where f(x,y) = constant</p>
                            <p style="margin: 0.5rem 0;"><strong>Domain:</strong> x ∈ [{x_min}, {x_max}], y ∈ [{y_min}, {y_max}]</p>
                            <p style="margin: 0.5rem 0 0 0; font-style: italic; color: #6c757d;">💡 Each contour line represents points with the same function value</p>
                        </div>
                        """, unsafe_allow_html=True)
                    except Exception as e:
                        st.markdown(f"""
                        <div style="background: linear-gradient(135deg, #ffebee, #ffcdd2); border-radius: 10px; padding: 1rem; margin: 1rem 0; border-left: 4px solid #f44336;">
                            <p style="margin: 0; color: #c62828;"><strong>❌ Error creating contour plot:</strong> {str(e)}</p>
                        </div>
                        """, unsafe_allow_html=True)
                
                with tab3:
                    st.markdown("""
                    <div class="plot-container fade-in">
                        <h3 style="text-align: center; color: #495057; margin-bottom: 1rem;">➡️ Gradient Vector Field</h3>
                    </div>
                    """, unsafe_allow_html=True)
                    try:
                        gradient_fig = create_gradient_field(expression, x_range, y_range, arrow_density)
                        st.plotly_chart(gradient_fig, use_container_width=True)
                        
                        st.markdown(f"""
                        <div style="background: linear-gradient(145deg, #f8f9fa, #e9ecef); border-radius: 10px; padding: 1.5rem; margin: 1rem 0; border-left: 4px solid #17a2b8;">
                            <h4 style="margin: 0 0 1rem 0; color: #495057;">➡️ Vector Field Information</h4>
                            <p style="margin: 0.5rem 0;"><strong>Gradient Field:</strong> ∇f(x,y) = (∂f/∂x, ∂f/∂y)</p>
                            <p style="margin: 0.5rem 0;"><strong>Function:</strong> <code>f(x,y) = {expression}</code></p>
                            <p style="margin: 0.5rem 0;"><strong>Arrows show:</strong> Direction of steepest increase</p>
                            <p style="margin: 0.5rem 0;"><strong>Arrow Density:</strong> {arrow_density}×{arrow_density} grid</p>
                            <p style="margin: 0.5rem 0 0 0; font-style: italic; color: #6c757d;">💡 Arrows point uphill - toward increasing function values</p>
                        </div>
                        """, unsafe_allow_html=True)
                    except Exception as e:
                        st.markdown(f"""
                        <div style="background: linear-gradient(135deg, #ffebee, #ffcdd2); border-radius: 10px; padding: 1rem; margin: 1rem 0; border-left: 4px solid #f44336;">
                            <p style="margin: 0; color: #c62828;"><strong>❌ Error creating gradient field:</strong> {str(e)}</p>
                        </div>
                        """, unsafe_allow_html=True)
    
    except Exception as e:
        st.markdown(f"""
        <div style="background: linear-gradient(135deg, #ffebee, #ffcdd2); border-radius: 15px; padding: 1.5rem; margin: 1.5rem 0; border-left: 4px solid #f44336;">
            <h4 style="margin: 0 0 1rem 0; color: #c62828;">❌ Processing Error</h4>
            <p style="margin: 0.5rem 0; color: #d32f2f;"><strong>Error:</strong> {str(e)}</p>
            <div style="background: rgba(255,255,255,0.7); border-radius: 8px; padding: 1rem; margin: 1rem 0;">
                <h5 style="margin: 0 0 0.5rem 0; color: #1976d2;">💡 Troubleshooting Tips:</h5>
                <ul style="margin: 0; color: #424242;">
                    <li>Ensure OpenAI API key is set for natural language input</li>
                    <li>Use standard notation: ** for powers, * for multiplication</li>
                    <li>Supported functions: sin, cos, tan, exp, log, sqrt, abs</li>
                    <li>Variables must be 'x' and 'y' only</li>
                </ul>
            </div>
        </div>
        """, unsafe_allow_html=True)

# Enhanced information section
st.markdown("""
<div style="margin: 3rem 0 2rem 0;">
    <h2 style="text-align: center; background: linear-gradient(135deg, #667eea, #764ba2); -webkit-background-clip: text; -webkit-text-fill-color: transparent; background-clip: text;">
        📚 Complete Guide & Examples
    </h2>
</div>
""", unsafe_allow_html=True)

# Create expandable sections with enhanced styling
col1, col2 = st.columns(2)

with col1:
    with st.expander("🔢 Mathematical Functions & Syntax", expanded=False):
        st.markdown("""
        <div style="background: linear-gradient(145deg, #f8f9fa, #e9ecef); border-radius: 10px; padding: 1rem;">
            <h4 style="color: #495057; margin: 0 0 1rem 0;">Supported Operations</h4>
            <ul>
                <li><strong>Basic:</strong> <code>+</code>, <code>-</code>, <code>*</code>, <code>/</code>, <code>**</code> (power)</li>
                <li><strong>Trigonometric:</strong> <code>sin(x)</code>, <code>cos(x)</code>, <code>tan(x)</code></li>
                <li><strong>Exponential:</strong> <code>exp(x)</code>, <code>log(x)</code>, <code>sqrt(x)</code></li>
                <li><strong>Constants:</strong> <code>pi</code>, <code>e</code></li>
            </ul>
        </div>
        """, unsafe_allow_html=True)

with col2:
    with st.expander("🎨 Example Functions", expanded=False):
        st.markdown("""
        <div style="background: linear-gradient(145deg, #f8f9fa, #e9ecef); border-radius: 10px; padding: 1rem;">
            <h4 style="color: #495057; margin: 0 0 1rem 0;">Try These Functions</h4>
            <ul>
                <li><code>x**2 + y**2</code> - Paraboloid</li>
                <li><code>sin(x) * cos(y)</code> - Wave surface</li>
                <li><code>exp(-(x**2 + y**2))</code> - Gaussian</li>
                <li><code>x**2 - y**2</code> - Saddle point</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)

with st.expander("🤖 Natural Language Examples", expanded=False):
    st.markdown("""
    <div style="background: linear-gradient(145deg, #e3f2fd, #bbdefb); border-radius: 10px; padding: 1.5rem;">
        <h4 style="color: #1565c0; margin: 0 0 1rem 0;">AI-Powered Input Examples</h4>
        <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 1rem;">
            <div>
                <h5 style="color: #1976d2;">Simple Descriptions:</h5>
                <ul style="color: #424242;">
                    <li>"Plot x squared plus y squared"</li>
                    <li>"Graph a sine wave"</li>
                    <li>"Show me a saddle function"</li>
                </ul>
            </div>
            <div>
                <h5 style="color: #1976d2;">Complex Functions:</h5>
                <ul style="color: #424242;">
                    <li>"Gaussian bell curve in 3D"</li>
                    <li>"Ripple effect function"</li>
                    <li>"Mexican hat function"</li>
                </ul>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

# Enhanced footer with credits and additional info
st.markdown("""
<div style="margin-top: 4rem; padding: 2rem; background: linear-gradient(135deg, #667eea, #764ba2); border-radius: 15px; text-align: center;">
    <h3 style="color: white; margin: 0 0 1rem 0;">🚀 Powered by Advanced Technologies</h3>
    <p style="color: rgba(255,255,255,0.9); margin: 0; font-size: 1.1rem;">
        Streamlit • OpenAI GPT-4o • SymPy • Plotly • NumPy
    </p>
    <p style="color: rgba(255,255,255,0.7); margin: 1rem 0 0 0; font-size: 0.9rem;">
        Transform mathematical concepts into stunning visualizations with AI assistance
    </p>
</div>
""", unsafe_allow_html=True)
