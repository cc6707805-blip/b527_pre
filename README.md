---
title: Matchmystic
emoji: 🐨
colorFrom: blue
colorTo: purple
sdk: streamlit
sdk_version: 1.37.0
app_file: app.py
pinned: false
license: mit
---

This is streamlit app for a football (soccer) analytics platform. This app uses statistical models saved as .sav files ("rf.sav", "mlp.sav", "lr.sav") and runs them in scikit-learn. The app uses the .csv file "teams_dict.csv" to match teams with each other, as they use different naming conventions across different datasets. A series of helper functions are found in "utils.py". 

To run the app, first make sure all the requirements in the "requirements.txt" files are installed. Then, run the following command in your terminal "streamlit run app.py". The terminal will give you a local URL to navigate to to see the app.