SharpJunior backend on Render (private GitHub repo)
===================================================

REPO LAYOUT
  backend/        main API (video, TTS, parent, brainbox)
  moral_backend/  Kindness Castle model API
  render.yaml     tells Render to create both services (Blueprint)
  NO .env and NO model files are in this repo. Keys go into Render's dashboard.

STEP 1  GitHub (PowerShell, inside this folder)
  git init
  git add .
  git status          <- check: no .env, no .pt files listed
  git commit -m "backend"
  git branch -M main
  git remote add origin https://github.com/YOUR_USER/sharpjunior-backend.git
  git push -u origin main
  (create the repo first on github.com as PRIVATE, empty, no README)

STEP 2  Render Blueprint
  Render dashboard > New > Blueprint > connect GitHub > pick the repo.
  It creates 2 services: sharpjunior-api (pro max, 30 GB disk at /data) and
  sharpjunior-moral (pro, 5 GB disk at /app/model), region Singapore.
  If Render rejects the plan name "pro max", create the Blueprint anyway and
  change the plan in the service Settings, or edit render.yaml.
  The first build takes 10+ minutes (torch). Both services start WITHOUT models.

STEP 3  Secret keys (sharpjunior-api > Environment)
  Use "Add from .env" and paste the contents of your LOCAL backend/.env
  (GEMINI_API_KEY, CF_*, SMTP_*, SUPABASE_*, GROQ_API_KEY, HF_TOKEN,
   TOGETHER_API_KEY, G2P_URL, G2P_KEY, PASS_THRESHOLD).
  Do NOT paste ALLOWED_ORIGINS, DATA_DIR etc. again; render.yaml already sets them.
  Save, Render redeploys.

STEP 4  Upload models (paid services allow SSH)
  1. Render > Account Settings > SSH Public Keys: add your key.
  2. Service > Connect > SSH shows the address (srv-xxxx@ssh.singapore.render.com).
  3. PowerShell:
     ssh srv-API@ssh.singapore.render.com "mkdir -p /data/models"
     scp C:\Users\HP\Downloads\vitsiboy_ckpt_460000.pt srv-API@ssh.singapore.render.com:/data/models/
     scp E:\vitsiboy_ckpt_339000.pt srv-API@ssh.singapore.render.com:/data/models/
     scp -r PATH_TO\moral_values_backend\backend\model\* srv-MORAL@ssh.singapore.render.com:/app/model/
  If scp fails with a protocol error, retry with: scp -O ...
  The moral model folder must include config.json, weights and tokenizer files.

STEP 5  Custom domains (Namecheap > Advanced DNS)
  Render > service > Settings > Custom Domains:
     sharpjunior-api   -> api.sharpjunior.me
     sharpjunior-moral -> moral.sharpjunior.me
  Render shows a CNAME target for each. Add in Namecheap:
     CNAME  api    xxxx.onrender.com
     CNAME  moral  yyyy.onrender.com
  Do not touch other records (MX etc.).

STEP 6  Check in browser
  https://api.sharpjunior.me/api/health
  https://api.sharpjunior.me/api/narrator/alish/health   (checkpoint_found true)
  https://moral.sharpjunior.me/health                    (status ok)
  https://moral.sharpjunior.me/get-question

STEP 7  Frontend (Vercel) env variables, then redeploy
  VITE_API_URL=https://api.sharpjunior.me
  VITE_MORAL_API_URL=https://moral.sharpjunior.me
  Supabase > Authentication > URL Configuration: add https://sharpjunior.me
  and https://www.sharpjunior.me

NOTES
  - Credits expire 1 April 2027. Decide before then where to host.
  - Videos, database, parent_store.json, alish_out live on the /data disk.
  - Rotate every key that was ever pasted in chat after it works.
