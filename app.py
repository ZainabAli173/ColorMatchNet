import streamlit as st
import torch
from PIL import Image
import torchvision.transforms as transforms
import torchvision.models as models
import torch.nn.functional as F


# ==========================
# Page Configuration
# ==========================

st.set_page_config(
    page_title="ColorMatchNet",
    page_icon="Streamlit",
    layout="wide"
)


# ==========================
# Professional Styling
# ==========================

st.markdown("""
<style>

.stApp {
    background-color: #fafafa;
}


/* Main heading */

h1 {
    color: #1f4e79;
    text-align: center;
    font-weight: 700;
}


h2, h3 {
    color: #34495e;
}


/* Cards */

.card {

    background-color: white;
    padding: 20px;
    border-radius: 12px;
    border: 1px solid #e6e6e6;
    margin-bottom: 15px;

}


/* PASS */

.pass-box {

    background-color: #e8f5e9;
    color: #2e7d32;
    padding: 12px;
    border-radius: 8px;
    font-weight: bold;

}


/* FAIL */

.fail-box {

    background-color: #ffebee;
    color: #c62828;
    padding: 12px;
    border-radius: 8px;
    font-weight: bold;

}


/* Best */

.best-box {

    background-color: #f3f8ff;
    border-left: 5px solid #1f4e79;
    padding: 20px;
    border-radius: 10px;

}


</style>
""", unsafe_allow_html=True)



# ==========================
# Device
# ==========================

device = torch.device(
    "cuda" if torch.cuda.is_available()
    else "cpu"
)



# ==========================
# Sidebar
# ==========================

st.sidebar.title(" Model Information")

st.sidebar.write(
"""
**Architecture:**  
ResNet18 CNN


**Technique:**  
Deep Feature Extraction  
+ Cosine Similarity






**Threshold:**  
96.4%

"""
)



# ==========================
# Load Model
# ==========================

model = models.resnet18(weights=None)

model.fc = torch.nn.Linear(512,2)


checkpoint = torch.load(
    "checkpoint.pth",
    map_location=device
)


state_dict = checkpoint["model_state_dict"]


new_state_dict = {}


for key,value in state_dict.items():

    new_state_dict[
        key.replace("model.","")
    ] = value



model.load_state_dict(new_state_dict)



# Remove classifier

model.fc = torch.nn.Identity()


model.to(device)

model.eval()



# ==========================
# Transform
# ==========================

transform = transforms.Compose([

    transforms.Resize((224,224)),

    transforms.ToTensor()

])



# ==========================
# Feature Extraction
# ==========================

def extract_features(image):

    image = image.convert("RGB")

    image = transform(image)

    image = image.unsqueeze(0).to(device)


    with torch.no_grad():

        features = model(image)


    return features.squeeze()



# ==========================
# Similarity Calculation
# ==========================

def calculate_similarity(img1,img2):

    f1 = extract_features(img1)

    f2 = extract_features(img2)


    similarity = F.cosine_similarity(

        f1.unsqueeze(0),

        f2.unsqueeze(0)

    )


    return similarity.item()*100



# ==========================
# Match Category
# ==========================

def get_match_category(score):

    if score >= 95:

        return "Perfect Match ✅"

    elif score >= 90:

        return "Excellent Match 👍"

    elif score >= 85:

        return "Good Match"

    elif score >= 80:

        return "Poor Match"

    else:

        return "Very Poor Match"



# ==========================
# Title
# ==========================

st.title("ColorMatchNet")


st.markdown(
"""
<div style='text-align:center;font-size:18px;color:#555;'>

AI-Based Image Similarity Detection System  
Using Deep Learning Feature Matching

</div>
""",
unsafe_allow_html=True
)



st.write("")


# ==========================
# Upload Section
# ==========================

original_file = st.file_uploader(

    "📌 Upload Original Image",

    type=["jpg","png","jpeg"]

)



comparison_files = st.file_uploader(

    "📌 Upload Comparison Images",

    type=["jpg","png","jpeg"],

    accept_multiple_files=True

)



# ==========================
# Processing
# ==========================


if original_file and comparison_files:


    original_image = Image.open(original_file)


    st.subheader("Original Image")


    st.image(

        original_image,

        width=300

    )


    results=[]


    for file in comparison_files:


        compare_image = Image.open(file)


        score = calculate_similarity(

            original_image,

            compare_image

        )


        category = get_match_category(score)


        prediction = (

            "PASS ✅"

            if score >= 96.4

            else

            "FAIL ❌"

        )


        results.append({

            "name":file.name,

            "score":score,

            "category":category,

            "prediction":prediction,

            "image":compare_image

        })



    st.divider()


    st.header("📊 Comparison Results")



    for r in results:


        col1,col2 = st.columns(2)



        with col1:

            st.image(

                r["image"],

                caption=r["name"],

                width=250

            )



        with col2:


            st.markdown(

            '<div class="card">',

            unsafe_allow_html=True

            )


            st.write(

                f"### {r['name']}"

            )


            st.write(

                f"**Similarity:** {r['score']:.2f}%"

            )


            st.write(

                f"**Category:** {r['category']}"

            )


            if "PASS" in r["prediction"]:


                st.markdown(

                '<div class="pass-box">PASS ✅</div>',

                unsafe_allow_html=True

                )


            else:


                st.markdown(

                '<div class="fail-box">FAIL ❌</div>',

                unsafe_allow_html=True

                )


            st.markdown(

            '</div>',

            unsafe_allow_html=True

            )



    # ==========================
    # Best Match
    # ==========================


    best = max(

        results,

        key=lambda x:x["score"]

    )


    st.divider()


    st.header("Most Similar Image")



    st.markdown(

    '<div class="best-box">',

    unsafe_allow_html=True

    )


    st.image(

        best["image"],

        width=300

    )


    st.write(

        f"**Image:** {best['name']}"

    )


    st.write(

        f"**Highest Similarity:** {best['score']:.2f}%"

    )


    st.write(

        f"**Category:** {best['category']}"

    )


    st.markdown(

    '</div>',

    unsafe_allow_html=True

    )