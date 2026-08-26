import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# =========================================================
# PAGE CONFIG
# =========================================================

st.set_page_config(
    page_title="Student Performance AI",
    page_icon="🎓",
    layout="wide"
)


# =========================================================
# CUSTOM CSS
# =========================================================

st.markdown("""
<style>

.main {
    padding-top: 1rem;
}

.hero {
    padding: 30px;
    border-radius: 18px;
    margin-bottom: 25px;
    background: linear-gradient(135deg, #1e3a8a, #2563eb);
    color: white;
}

.hero h1 {
    font-size: 42px;
    margin-bottom: 5px;
}

.hero p {
    font-size: 18px;
    opacity: 0.9;
}

.metric-card {
    padding: 20px;
    border-radius: 15px;
    background-color: #f5f7fb;
    text-align: center;
    border: 1px solid #e5e7eb;
}

.prediction-card {
    padding: 30px;
    border-radius: 20px;
    text-align: center;
    background-color: #eef6ff;
    border: 1px solid #bfdbfe;
    margin-top: 20px;
}

.prediction-score {
    font-size: 48px;
    font-weight: 700;
}

.footer {
    text-align: center;
    color: #777;
    padding: 25px;
}

</style>
""", unsafe_allow_html=True)


# =========================================================
# LOAD DATA
# =========================================================

@st.cache_data
def load_data():

    return pd.read_csv("data/student_data.csv")


df = load_data()


# =========================================================
# FEATURES AND TARGET
# =========================================================

X = df.drop("final_score", axis=1)

y = df["final_score"]


# =========================================================
# TRAIN / TEST SPLIT
# =========================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)


# =========================================================
# MODELS
# =========================================================

linear_model = LinearRegression()

tree_model = DecisionTreeRegressor(
    max_depth=4,
    random_state=42
)

forest_model = RandomForestRegressor(
    n_estimators=100,
    max_depth=5,
    random_state=42
)


# Train models

linear_model.fit(X_train, y_train)

tree_model.fit(X_train, y_train)

forest_model.fit(X_train, y_train)


# Predictions

linear_pred = linear_model.predict(X_test)

tree_pred = tree_model.predict(X_test)

forest_pred = forest_model.predict(X_test)


# =========================================================
# MODEL METRICS
# =========================================================

linear_mae = mean_absolute_error(y_test, linear_pred)
linear_mse = mean_squared_error(y_test, linear_pred)
linear_r2 = r2_score(y_test, linear_pred)

tree_mae = mean_absolute_error(y_test, tree_pred)
tree_mse = mean_squared_error(y_test, tree_pred)
tree_r2 = r2_score(y_test, tree_pred)

forest_mae = mean_absolute_error(y_test, forest_pred)
forest_mse = mean_squared_error(y_test, forest_pred)
forest_r2 = r2_score(y_test, forest_pred)


# =========================================================
# HERO SECTION
# =========================================================

st.markdown("""
<div class="hero">

<h1>🎓 Student Performance AI</h1>

<p>
Machine Learning based student final score prediction
and academic performance analysis.
</p>

</div>
""", unsafe_allow_html=True)


# =========================================================
# SIDEBAR
# =========================================================

st.sidebar.title("🎛️ Navigation")

page = st.sidebar.radio(
    "Go to",
    [
        "🔮 Prediction",
        "📊 Model Performance",
        "📈 Data Analysis",
        "🤖 About Project"
    ]
)


# =========================================================
# PREDICTION PAGE
# =========================================================

if page == "🔮 Prediction":

    st.header("🔮 Predict Student Performance")

    st.write(
        "Enter the student's academic and behavioral information below."
    )

    col1, col2 = st.columns(2)


    with col1:

        study_hours = st.number_input(
            "📚 Study Hours",
            min_value=0.0,
            max_value=24.0,
            value=6.0,
            step=0.5
        )

        attendance = st.number_input(
            "📅 Attendance (%)",
            min_value=0.0,
            max_value=100.0,
            value=85.0,
            step=1.0
        )

        previous_score = st.number_input(
            "📝 Previous Score",
            min_value=0.0,
            max_value=100.0,
            value=75.0,
            step=1.0
        )


    with col2:

        assignment_score = st.number_input(
            "📋 Assignment Score",
            min_value=0.0,
            max_value=100.0,
            value=80.0,
            step=1.0
        )

        sleep_hours = st.number_input(
            "😴 Sleep Hours",
            min_value=0.0,
            max_value=24.0,
            value=8.0,
            step=0.5
        )

        participation = st.number_input(
            "🙋 Participation",
            min_value=0.0,
            max_value=10.0,
            value=8.0,
            step=1.0
        )


    st.write("")


    if st.button(
        "🚀 Predict Final Score",
        use_container_width=True
    ):

        student = pd.DataFrame({

            "study_hours": [study_hours],

            "attendance": [attendance],

            "previous_score": [previous_score],

            "assignment_score": [assignment_score],

            "sleep_hours": [sleep_hours],

            "participation": [participation]

        })


        prediction = linear_model.predict(student)[0]

        prediction = max(0, min(100, prediction))


        # Result

        st.markdown(
            f"""
            <div class="prediction-card">

            <h3>Predicted Final Score</h3>

            <div class="prediction-score">
            {prediction:.2f}/100
            </div>

            </div>
            """,
            unsafe_allow_html=True
        )


        # Performance category

        if prediction >= 90:

            st.success(
                "🏆 Excellent performance! The predicted score is very high."
            )

        elif prediction >= 75:

            st.info(
                "⭐ Good performance! There is a strong predicted outcome."
            )

        elif prediction >= 60:

            st.warning(
                "📚 Average performance. There is room for improvement."
            )

        else:

            st.error(
                "⚠️ Low predicted performance. Academic improvement may be needed."
            )


        st.subheader("📋 Input Summary")

        summary = pd.DataFrame({

            "Feature": [
                "Study Hours",
                "Attendance",
                "Previous Score",
                "Assignment Score",
                "Sleep Hours",
                "Participation"
            ],

            "Value": [
                study_hours,
                f"{attendance}%",
                previous_score,
                assignment_score,
                sleep_hours,
                participation
            ]

        })

        st.dataframe(
            summary,
            use_container_width=True,
            hide_index=True
        )


# =========================================================
# MODEL PERFORMANCE
# =========================================================

elif page == "📊 Model Performance":

    st.header("📊 Machine Learning Model Performance")

    st.write(
        "Three regression algorithms were trained and evaluated "
        "using the same train/test split."
    )


    # Metric cards

    c1, c2, c3 = st.columns(3)


    with c1:

        st.markdown(
            f"""
            <div class="metric-card">

            <h3>Linear Regression</h3>

            <p>R² Score</p>

            <h2>{linear_r2:.4f}</h2>

            </div>
            """,
            unsafe_allow_html=True
        )


    with c2:

        st.markdown(
            f"""
            <div class="metric-card">

            <h3>Decision Tree</h3>

            <p>R² Score</p>

            <h2>{tree_r2:.4f}</h2>

            </div>
            """,
            unsafe_allow_html=True
        )


    with c3:

        st.markdown(
            f"""
            <div class="metric-card">

            <h3>Random Forest</h3>

            <p>R² Score</p>

            <h2>{forest_r2:.4f}</h2>

            </div>
            """,
            unsafe_allow_html=True
        )


    st.subheader("Model Comparison")


    comparison = pd.DataFrame({

        "Model": [
            "Linear Regression",
            "Decision Tree",
            "Random Forest"
        ],

        "MAE": [
            linear_mae,
            tree_mae,
            forest_mae
        ],

        "MSE": [
            linear_mse,
            tree_mse,
            forest_mse
        ],

        "R² Score": [
            linear_r2,
            tree_r2,
            forest_r2
        ]

    })


    st.dataframe(
        comparison.style.format({
            "MAE": "{:.4f}",
            "MSE": "{:.4f}",
            "R² Score": "{:.4f}"
        }),
        use_container_width=True,
        hide_index=True
    )


    st.subheader("R² Score Comparison")


    fig, ax = plt.subplots(figsize=(9, 5))

    ax.bar(
        comparison["Model"],
        comparison["R² Score"]
    )

    ax.set_ylabel("R² Score")

    ax.set_ylim(0, 1)

    ax.set_title("Model Performance Comparison")

    plt.xticks(rotation=15)

    st.pyplot(fig)


# =========================================================
# DATA ANALYSIS
# =========================================================

elif page == "📈 Data Analysis":

    st.header("📈 Dataset Analysis")

    st.write(
        "Exploratory analysis of the student performance dataset."
    )


    c1, c2, c3 = st.columns(3)


    with c1:
        st.metric(
            "Students",
            len(df)
        )


    with c2:
        st.metric(
            "Features",
            len(X.columns)
        )


    with c3:
        st.metric(
            "Average Final Score",
            f"{df['final_score'].mean():.2f}"
        )


    st.subheader("Dataset")

    st.dataframe(
        df,
        use_container_width=True
    )


    st.subheader("Study Hours vs Final Score")


    fig, ax = plt.subplots(figsize=(9, 5))

    ax.scatter(
        df["study_hours"],
        df["final_score"]
    )

    ax.set_xlabel("Study Hours")

    ax.set_ylabel("Final Score")

    ax.set_title(
        "Study Hours vs Final Score"
    )

    st.pyplot(fig)


    st.subheader("Correlation Matrix")


    correlation = df.corr(numeric_only=True)


    fig, ax = plt.subplots(figsize=(9, 7))

    image = ax.imshow(correlation, aspect="auto")

    ax.set_xticks(range(len(correlation.columns)))

    ax.set_yticks(range(len(correlation.columns)))

    ax.set_xticklabels(
        correlation.columns,
        rotation=45,
        ha="right"
    )

    ax.set_yticklabels(
        correlation.columns
    )

    fig.colorbar(image)

    st.pyplot(fig)


# =========================================================
# ABOUT
# =========================================================

elif page == "🤖 About Project":

    st.header("🤖 About This Project")

    st.write("""
    Student Performance AI is a machine learning project designed
    to estimate a student's final score using academic and
    behavioral features.
    """)

    st.subheader("Technology Stack")

    st.markdown("""
    - 🐍 Python
    - 🐼 Pandas
    - 🔢 NumPy
    - 📊 Matplotlib
    - 🤖 Scikit-learn
    - 🌐 Streamlit
    """)

    st.subheader("Machine Learning Models")

    st.markdown("""
    1. Linear Regression
    2. Decision Tree Regression
    3. Random Forest Regression
    """)

    st.subheader("Features Used")

    st.markdown("""
    - Study Hours
    - Attendance
    - Previous Score
    - Assignment Score
    - Sleep Hours
    - Participation
    """)

    st.warning(
        "This project currently uses a small educational dataset "
        "created for demonstration and learning. Its model scores "
        "should not be interpreted as real-world academic accuracy."
    )


# =========================================================
# FOOTER
# =========================================================

st.markdown(
    """
    <div class="footer">

    Built by <b>Priyanshu Rawat</b> |
    B.Tech CSE (AI & ML) |

    Student Performance Prediction Project

    </div>
    """,
    unsafe_allow_html=True
)