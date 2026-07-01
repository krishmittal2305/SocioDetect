
import streamlit as st
import tensorflow as tf
from keras.models import Sequential, load_model
import pandas as pd
import numpy as np
import gc
import json
import os
import hmac
from PIL import Image

from config import MODEL_PATH, BANNER_IMAGE_PATH, DATABASE_PATH, FEATURE_COLUMNS, BACKGROUND_MEANS_PATH


# ──────────────────────────────────────────────────────────────────────
# BUG FIX #6 — Unsalted SHA-256 password hashing
#
# WHAT WAS WRONG:
#   The original make_hashes() applied plain SHA-256 with no salt:
#       hashlib.sha256(str.encode(password)).hexdigest()
#   SHA-256 is deterministic: the same password always produces the
#   same hash.  An attacker who obtains data.db can crack passwords
#   instantly using precomputed rainbow tables or dictionary lookups.
#   Even two users who pick the same password share identical hashes,
#   leaking that fact to anyone with read access.
#
# FIX:
#   Use hashlib.pbkdf2_hmac with a per-user random salt (16 bytes).
#   The salt is prepended to the stored hash so verify can recover it.
#   pbkdf2_hmac iterates the hash function 260 000 times (OWASP 2023
#   minimum for SHA-256), making brute-force dramatically more expensive.
#   In production, prefer bcrypt/scrypt/argon2 via the `passlib` library.
# ──────────────────────────────────────────────────────────────────────
import hashlib

def make_hashes(password):
    """Hash *password* with a random 16-byte salt using PBKDF2-HMAC-SHA256."""
    salt = os.urandom(16)
    dk = hashlib.pbkdf2_hmac('sha256', password.encode(), salt, iterations=260_000)
    # Store salt + derived-key together so verify can split them apart.
    return (salt + dk).hex()

def check_hashes(password, stored_hex):
    """Return True if *password* matches the salted hash in *stored_hex*."""
    raw = bytes.fromhex(stored_hex)
    salt, stored_dk = raw[:16], raw[16:]
    dk = hashlib.pbkdf2_hmac('sha256', password.encode(), salt, iterations=260_000)
    # Constant-time comparison via hmac.compare_digest to prevent timing attacks.
    return hmac.compare_digest(dk, stored_dk)


# DB connection path sourced from config.py so it resolves correctly
# regardless of the caller's working directory.
import sqlite3 
conn = sqlite3.connect(str(DATABASE_PATH), check_same_thread=False)
c = conn.cursor()
# DB  Functions
def create_usertable():
    c.execute('CREATE TABLE IF NOT EXISTS userstable(username TEXT,password TEXT)')


def add_userdata(username,password):
    c.execute('INSERT INTO userstable(username,password) VALUES (?,?)',(username,password))
    conn.commit()

def login_user(username,password):
    # ──────────────────────────────────────────────────────────────────
    # NOTE — Login query change for salted hashing
    #
    # With plain SHA-256 the original code could match the password in
    # SQL:  WHERE username = ? AND password = ?
    # With salted hashes every hash is unique even for identical
    # passwords, so we must fetch the stored hash by username alone,
    # then verify in Python with check_hashes().
    # ──────────────────────────────────────────────────────────────────
    c.execute('SELECT * FROM userstable WHERE username = ?',(username,))
    data = c.fetchall()
    return data


def view_all_users():
    c.execute('SELECT * FROM userstable')
    data = c.fetchall()
    return data


    



def main():
    st.sidebar.subheader("Fake Profile Detection")
    st.title("Fake Twitter Profile Detection")
	
	
    # Image path sourced from config.py — resolved relative to the script's
    # own directory so it works regardless of the caller's working directory.
    # (see config.py for the full rationale on centralised path constants.)
    if BANNER_IMAGE_PATH.exists():
        image = Image.open(BANNER_IMAGE_PATH)
        col1, col2, col3 = st.columns([1,6,1])
        with col1:
                st.write("")
        with col2:
                st.image(image, width=300)
        with col3:
                st.write("")
    else:
        st.warning(f"Banner image not found at {BANNER_IMAGE_PATH}")
			
 
    menu = ["Home","Login","SignUp"]
    choice = st.sidebar.selectbox("Menu",menu)
    
    

    if choice == "Home":
        st.subheader("Fake Profile Detection using Machine Learning")

            
    elif choice == "Login":
        st.subheader("Please Enter Valid Credentials")

        username = st.sidebar.text_input("User Name")
        password = st.sidebar.text_input("Password",type='password')
        if st.sidebar.checkbox("Login/Logout"):
            create_usertable()
            # ──────────────────────────────────────────────────────────
            # FIX #6 (cont.) — Salted-hash aware login flow
            #
            # With salted hashing we can no longer compare hashes in SQL
            # because each hash is unique.  Instead we fetch the row by
            # username, then verify the password in Python.
            # ──────────────────────────────────────────────────────────
            rows = login_user(username, password)
            result = False
            if rows:
                stored_hash = rows[0][1]  # password column
                result = check_hashes(password, stored_hash)
            if result:
                st.success("Logged In as {}".format(username))
                st.sidebar.success("login Success.")

                # ──────────────────────────────────────────────
                # Prediction input form
                #
                # The form collects the same raw inputs that
                # model.py's engineer_features() needs, then
                # computes the 3 engineered ratios identically
                # so the inference vector matches training.
                # ──────────────────────────────────────────────
                from datetime import date, datetime

                col1, col2 = st.columns([1,1])
                with st.form(key='my_form'):
                    sc   = col1.number_input("Tweets Count (statuses_count)",   min_value=0, value=100)
                    fc   = col2.number_input("Followers Count",                  min_value=0, value=50)
                    frc  = col1.number_input("Following Count (friends_count)",  min_value=0, value=100)
                    frrc = col2.number_input("Favorites Count",                  min_value=0, value=20)
                    lc   = col1.number_input("Listed Count",                     min_value=0, value=0)
                    has_url = col2.checkbox("Profile has a URL")
                    has_tz  = col1.checkbox("Profile has a Time Zone")
                    acct_created = col2.date_input(
                        "Account Creation Date",
                        value=date(2020, 1, 1),
                        help="Used to compute statuses-per-day (tweet rate)."
                    )

                    submit_button = st.form_submit_button(label='Submit')
                    if(submit_button):
                        # ── Raw base features ────────────────────
                        statuses   = float(sc)
                        followers  = float(fc)
                        friends    = float(frc)
                        favourites = float(frrc)
                        listed     = float(lc)
                        url_flag   = 1.0 if has_url else 0.0
                        tz_flag    = 1.0 if has_tz  else 0.0

                        # ── Engineered ratio 1: followers / friends
                        # (see model.py §2 for the bot-signal rationale)
                        ff_ratio = (followers / friends) if friends > 0 else 0.0

                        # ── Engineered ratio 2: statuses per day
                        # Account age in days from creation to today,
                        # clamped to ≥ 1 to avoid division by zero.
                        age_days = max((date.today() - acct_created).days, 1)
                        spd = statuses / age_days

                        # ── Engineered ratio 3: favourites per status
                        fps = (favourites / statuses) if statuses > 0 else 0.0

                        # ── Assemble the 10-feature vector ───────
                        # Column order MUST match FEATURE_COLUMNS
                        # (imported from config.py) so the vector
                        # aligns with model.py's training layout.
                        raw_row = [
                            statuses, followers, friends, favourites,
                            listed, url_flag, tz_flag,
                            ff_ratio, spd, fps,
                        ]
                        df_user_prediction = pd.DataFrame(
                            [raw_row], columns=FEATURE_COLUMNS
                        ).astype(np.float64)

                        # ── Row-wise max normalisation ───────────
                        # Identical to model.py §3: divide all
                        # features by the row's maximum value so
                        # every input falls into [0, 1].
                        row_values = df_user_prediction.values[0]
                        row_max = row_values.max()
                        if row_max == 0:
                            row_max = 1
                        df_user_prediction.iloc[0] = row_values / row_max

                        st.subheader("Normalised feature vector")
                        st.write(df_user_prediction)

                        # Model path sourced from config.py — single source of
                        # truth shared with model.py's save location.
                        if not MODEL_PATH.exists():
                            st.error(f"Model file not found at {MODEL_PATH}. Please run training script first.")
                            st.stop()
                            
                        model = load_model(str(MODEL_PATH))
                        prediction = model.predict(df_user_prediction)
                        prediction_value = prediction.item(0)
                        st.write(f"Raw sigmoid output: **{prediction_value:.4f}**")

                        # ──────────────────────────────────────────────
                        # BUG FIX #3 — Strict == -1.0 equality check on
                        #               a continuous prediction
                        #
                        # WHAT WAS WRONG:
                        #   The original code did:
                        #       if prediction_value == -1.0:
                        #           st.success("Profile is not Fake.")
                        #       if prediction_value != -1.0:
                        #           st.error("Profile is Fake.")
                        #
                        #   Neural-network outputs are continuous floats
                        #   (e.g. -0.9993, 0.0471, 0.8812).  The
                        #   probability of any float being *exactly*
                        #   -1.0 (64-bit IEEE 754) is effectively zero.
                        #   Therefore the == branch almost never triggers
                        #   and *every* profile is classified as "Fake",
                        #   regardless of the input.  The two `if`
                        #   statements are also not mutually exclusive
                        #   (should be if/else), so both could fire in
                        #   edge cases.
                        #
                        # FIX:
                        #   With the model now using sigmoid activation
                        #   (output ∈ [0, 1], see model.py fix #2), a
                        #   natural decision boundary is 0.5:
                        #     >= 0.5  →  Fake
                        #     <  0.5  →  Not Fake
                        #   Use if/else to guarantee mutual exclusivity.
                        # ──────────────────────────────────────────────
                        # ──────────────────────────────────────────────
                        # EXPLAINABILITY: Local Perturbation Importance
                        # ──────────────────────────────────────────────
                        if BACKGROUND_MEANS_PATH.exists():
                            bg_means = np.load(str(BACKGROUND_MEANS_PATH))
                            
                            max_diff = -1.0
                            top_feature_idx = -1
                            
                            # Perturb each feature by swapping it with the dataset mean
                            for i in range(len(FEATURE_COLUMNS)):
                                perturbed_input = df_user_prediction.copy()
                                perturbed_input.iloc[0, i] = bg_means[i]
                                
                                p_new = model.predict(perturbed_input, verbose=0).item(0)
                                diff = abs(prediction_value - p_new)
                                
                                if diff > max_diff:
                                    max_diff = diff
                                    top_feature_idx = i
                                    
                            top_feature = FEATURE_COLUMNS[top_feature_idx]
                            
                            if prediction_value >= 0.5:
                                st.error(f"Profile is Fake. Flagged mainly due to unusual **{top_feature}**.")
                            else:
                                st.success(f"Profile is not Fake. Cleared mainly due to normal **{top_feature}**.")
                        else:
                            # Fallback if model hasn't been re-trained yet to save means
                            if prediction_value >= 0.5:
                                st.error("Profile is Fake.")
                            else:
                                st.success("Profile is not Fake.")

                
                    
            else:
                st.warning("Incorrect Username/Password")




    elif choice == "SignUp":
        st.subheader("Create New Account")
        new_user = st.text_input("Username")
        new_password = st.text_input("Password",type='password')

        if st.button("Signup"):
            if not new_user.strip() or not new_password.strip():
                st.error("Username and Password cannot be empty.")
            else:
                create_usertable()
                existing = login_user(new_user, "")
                if existing:
                    st.error("Username already exists. Please choose a different one.")
                else:
                    # FIX #6 (cont.) — make_hashes now returns a salted PBKDF2
                    # hash, so each signup produces a unique hash even for
                    # identical passwords.
                    add_userdata(new_user,make_hashes(new_password))
                    st.success("You have successfully created a valid Account")
                    st.info("Go to Login Menu to login")



if __name__ == '__main__':
	main()