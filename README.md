# LSTM Next-Word Generator (Streamlit)

## Project structure
```
lstm_streamlit_app/
├── app.py
├── requirements.txt
├── .streamlit/config.toml
└── model/            <- put your .pkl file(s) here
```

## Run locally
```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

## Deploy on Streamlit Community Cloud
1. Copy your `.pkl` file(s) into `model/`.
2. Push the folder to a GitHub repo (if a file is over 100 MB, use Git LFS).
3. Go to https://share.streamlit.io -> New app -> pick the repo, branch, and `app.py`.
4. Deploy.

## Notes
- The tokenizer must be the one fitted in the notebook (`tokenizer.fit_on_texts([faqs])`). Without it the app cannot convert words to ids.
- Pin the same TensorFlow version you trained with in `requirements.txt`.
- Input length (56) is read from the model automatically.
