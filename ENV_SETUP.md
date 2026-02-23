# Environment Setup (.env)

Retail Doctor reads API keys and options from a `.env` file in the project root.

## 1. Create or edit `.env`

In the project root (`d:\Agent\Retail Doctor`), create a file named `.env` with:

```env
GEMINI_API_KEY=your_actual_gemini_key_here
HF_TOKEN=your_actual_huggingface_token_here
```

That’s the minimum. You can add optional variables (see below).

---

## 2. Where to get the keys

### GEMINI_API_KEY (Google AI Studio)

- **URL:** https://aistudio.google.com/apikey  
- **Steps:**
  1. Sign in with your Google account.
  2. Click **“Create API key”** (or “Get API key”).
  3. Choose or create a Google Cloud project.
  4. Copy the key (starts with `AIza...`).
- **Usage in Retail Doctor:** Vision analysis (store photos) uses the Gemini API. Without this key, the vision tool will not work.

---

### HF_TOKEN (Hugging Face)

- **URL:** https://huggingface.co/settings/tokens  
- **Steps:**
  1. Sign in or create an account at https://huggingface.co
  2. Open **Settings → Access tokens** (or go directly to the URL above).
  3. Click **“Create new token”**.
  4. Name it (e.g. `retail-doctor`), choose **Read** (or **Write** if you need to push models).
  5. Copy the token (starts with `hf_...`).
- **Usage in Retail Doctor:** Used when you run in **“smolagents (LLM Orchestrated)”** mode. In **“Direct”** mode you only need `GEMINI_API_KEY`.

---

## 3. Exact `.env` format

Use **no quotes** around values and **no spaces** around `=`:

```env
GEMINI_API_KEY=AIzaSyC...your_full_key...
HF_TOKEN=hf_...your_full_token...
```

Wrong:

```env
GEMINI_API_KEY = "AIzaSyC..."   # no spaces, no quotes
```

---

## 4. Optional variables

| Variable             | Default                          | Description                    |
|----------------------|----------------------------------|--------------------------------|
| `ORCHESTRATOR_MODEL` | `Qwen/Qwen2.5-72B-Instruct`      | Model used for LLM orchestration |
| `LOG_LEVEL`          | `INFO`                           | `DEBUG`, `INFO`, `WARNING`, `ERROR` |

Example:

```env
GEMINI_API_KEY=AIzaSyC...
HF_TOKEN=hf_...
ORCHESTRATOR_MODEL=Qwen/Qwen2.5-72B-Instruct
LOG_LEVEL=INFO
```

---

## 5. Security

- **Do not commit `.env`** to git. Add it to `.gitignore` if you use version control.
- Do not share your keys or paste them in public places (chat, issues, screenshots).
