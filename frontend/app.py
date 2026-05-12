import streamlit as st
import requests
from PIL import Image

API_URL = "http://localhost:8000"

st.set_page_config(page_title="Multimodal Chest X-Ray AI", layout="wide")
st.title("Multimodal Chest X-Ray Intelligence System")

tab1, tab2 = st.tabs(["Report Generation (Image → Text)", "RAG Model Comparison (QA)"])

# ----------------------------------------------------------------------
# TAB 1: Report Generation Mode
# ----------------------------------------------------------------------
with tab1:
    st.header("Automated Report Generation")
    uploaded_file = st.file_uploader("Upload Chest X-Ray Image", type=["jpg", "png", "jpeg"])
    
    if uploaded_file is not None:
        col1, col2 = st.columns(2)
        with col1:
            image = Image.open(uploaded_file)
            st.image(image, caption="Uploaded X-Ray", use_column_width=True)
            
        with col2:
            if st.button("Generate Medical Report"):
                with st.status("⚙️ Executing Hardware-Aware Cold-Swap...", expanded=True) as status:
                    st.write("🔄 Allocating Singleton Memory Manager...")
                    st.write("🧹 Clearing VRAM of inactive models...")
                    st.write("🧠 Loading MedGemma (4-bit NF4) to GPU...")
                    files = {"file": (uploaded_file.name, uploaded_file.getvalue(), uploaded_file.type)}
                    try:
                        response = requests.post(f"{API_URL}/api/generate-report", files=files)
                        if response.status_code == 200:
                            status.update(label="✅ Report Generation Complete", state="complete", expanded=False)
                            data = response.json()
                            if "error" in data:
                                st.error(data["error"])
                            else:
                                st.subheader("Visual Features Identified:")
                                # If it's a list, join it. If it's already a string, display it.
                                features = data.get("visual_features", [])
                                if isinstance(features, list):
                                    st.write(", ".join(features))
                                else:
                                    st.write(features)
                                
                                st.subheader("Generated Report:")
                                st.markdown(data.get("report", ""))
                        else:
                            st.error(f"Error: {response.text}")
                    except Exception as e:
                        st.error(f"Connection failed: {e}. Is the FastAPI server running?")

# ----------------------------------------------------------------------
# TAB 2: RAG Model Comparison
# ----------------------------------------------------------------------
with tab2:
    st.header("Grounded Question Answering (ColPali vs. CLIP)")
    st.markdown("Compare the context retrieval capabilities of **ColPali (Late Interaction)** vs **CLIP (Cosine Similarity)**.")
    
    query = st.text_input("Enter your clinical query (e.g., 'What is the state of the cardiomediastinal silhouette?')")
    
    if st.button("Retrieve and Answer"):
        if not query:
            st.warning("Please enter a query.")
        else:
            # Create a side-by-side comparison layout
            col1, col2 = st.columns(2)
            
            with col1:
                st.subheader("ColPali RAG (MaxSim)")
                with st.status("⚙️ Executing ColPali RAG Pipeline...", expanded=True) as status:
                    st.write("🔍 Running MaxSim Retrieval on CPU (RAM)...")
                    st.write("🧹 Triggering Cold-Swap: Clearing VRAM...")
                    st.write("🧠 Loading MedGemma (4-bit NF4) to GPU...")
                    try:
                        res_colpali = requests.post(f"{API_URL}/api/qa/colpali", json={"query": query})
                        if res_colpali.status_code == 200:
                            status.update(label="✅ ColPali Response Generated", state="complete", expanded=False)
                            data_col = res_colpali.json()
                            if "error" in data_col:
                                st.error(data_col["error"])
                            else:
                                st.success("Response Generated")
                                st.markdown(f"**Answer:** {data_col['answer']}")
                                
                                st.markdown("#### Retrieved Context")
                                for idx, doc in enumerate(data_col.get('retrieved_context', [])):
                                    try:
                                        img = Image.open(doc['image_path'])
                                        st.image(img, caption=f"Retrieved Image {idx+1}", use_column_width=True)
                                    except Exception:
                                        st.write("Image file not found.")
                                        
                                    if doc.get('report_path'):
                                        try:
                                            with open(doc['report_path'], 'r') as f:
                                                st.text_area(f"Report {idx+1}", f.read(), height=150)
                                        except Exception:
                                            st.write("Text report not found.")
                        else:
                            st.error("Error with ColPali endpoint.")
                    except Exception as e:
                        st.error(f"Connection failed: {e}")
                        
            with col2:
                st.subheader("CLIP Baseline RAG (Cosine)")
                with st.status("⚙️ Executing CLIP Baseline Pipeline...", expanded=True) as status:
                    st.write("🔍 Running Cosine Similarity Retrieval on CPU (RAM)...")
                    st.write("🧹 Triggering Cold-Swap: Clearing VRAM...")
                    st.write("🧠 Loading MedGemma (4-bit NF4) to GPU...")
                    try:
                        res_clip = requests.post(f"{API_URL}/api/qa/clip", json={"query": query})
                        if res_clip.status_code == 200:
                            status.update(label="✅ CLIP Response Generated", state="complete", expanded=False)
                            data_clip = res_clip.json()
                            if "error" in data_clip:
                                st.error(data_clip["error"])
                            else:
                                st.info("Response Generated")
                                st.markdown(f"**Answer:** {data_clip['answer']}")
                                
                                st.markdown("#### Retrieved Context")
                                for idx, doc in enumerate(data_clip.get('retrieved_context', [])):
                                    try:
                                        img = Image.open(doc['image_path'])
                                        st.image(img, caption=f"Retrieved Image {idx+1}", use_column_width=True)
                                    except Exception:
                                        st.write("Image file not found.")
                                        
                                    if doc.get('report_path'):
                                        try:
                                            with open(doc['report_path'], 'r') as f:
                                                st.text_area(f"Report {idx+1} (CLIP)", f.read(), height=150)
                                        except Exception:
                                            st.write("Text report not found.")
                        else:
                            st.error("Error with CLIP endpoint.")
                    except Exception as e:
                        st.error(f"Connection failed: {e}")
