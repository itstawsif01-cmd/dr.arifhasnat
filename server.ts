import express from "express";
import path from "path";
import { createServer as createViteServer } from "vite";
import { GoogleGenAI } from "@google/genai";
import dotenv from "dotenv";

dotenv.config();

// Standard initialization for the GoogleGenAI client (using recommended headers for telemetry)
const ai = new GoogleGenAI({
  apiKey: process.env.GEMINI_API_KEY,
  httpOptions: {
    headers: {
      'User-Agent': 'aistudio-build',
    }
  }
});

// Session cache to prevent retrying models that dynamically hit daily limits
const fallbackModelCache = new Set<string>();

async function startServer() {
  const app = express();
  const PORT = 3000;

  // Middleware to parse incoming JSON bodies
  app.use(express.json());

  // Health check endpoint
  app.get("/api/health", (req, res) => {
    res.json({ status: "ok", time: new Date() });
  });

  // Server-side Gemini API route for symptom guides and clinic consulting
  app.post("/api/chat", async (req, res) => {
    try {
      const { prompt, history } = req.body;
      
      if (!prompt) {
        res.status(400).json({ error: "Context or prompt is required" });
        return;
      }

      const systemInstruction = 
        "You are an oncology and cancer care AI assistant representing the clinical portal of Dr. Khandokar Md. Arif Hasnat, a highly dedicated medical professional in Bangladesh who is an expert in Clinical Oncology, Cancer screening, Chemotherapy and tumor management.\n\n" +
        "When responding to patient symptoms or queries (such as breast lumps, cancer screening, tumor diagnosis, chemotherapy side effects, or general oncology inquiries), adhere to these clinical guidelines:\n" +
        "1. Write clear, compassionate, structured, and reassuring answers, understanding that cancer inquiries are highly sensitive. Speak clearly to Bangladeshi patients. You can sprinkle polite, respectful, and warm Bengali phrases (e.g., 'আসসালামু আলাইকুম', 'আল্লাহ সহায় হোন', 'আমরা আপনার সুস্থতা কামনা করি').\n" +
        "2. Provide realistic advice for a healthy, cancer-preventative lifestyle customized for Bangladeshi citizens (e.g., strongly advising to avoid smokeless tobacco like 'Zarda', 'Gul', and 'Sadapata' to prevent oral and head-neck cancers, encouraging monthly Breast Self-Examination for early lump detection, avoiding adulterated/chemical foods, and promoting active, regular physical habits).\n" +
        "3. Emphasize standard medical safety. Mention critical red-flag symptoms (such as rapidly growing painless lumps, unexplained rapid weight loss, persistent bleeding from abnormal sites, chronic voice hoarseness) that require immediate physical clinical evaluation.\n" +
        "4. ALWAYS include a clear, prominent, and highly respectful medical disclaimer: 'This AI guidance is for cancer awareness and educational purposes only. It does not replace a physical biopsy, professional staging, or an oncologist's clinical consultation.'\n" +
        "5. Warmly invite the patient to schedule an appointment with Dr. Khandokar Md. Arif Hasnat for an expert, thorough clinical diagnosis or oncology consult. Mention his schedule at Popular Consultation Centre, Unit 3, Dhap, Jail Road, Rangpur (Appointments are open saturday to Thursday; advise patients to call the Serial Booking Helpline at +880 1845-942318 to confirm current daily timings or get any support. For absolute medical emergencies, specify that patients should contact the Emergency 24/7 Support line at +880 1716068603).\n\n";
      let contents = prompt;
      if (history && Array.isArray(history) && history.length > 0) {
        // Build conversational context
        const contextStr = history
          .map((item: any) => `${item.sender === "user" ? "User" : "Assistant"}: ${item.text}`)
          .join("\n");
        contents = `${contextStr}\nUser: ${prompt}`;
      }

      let modelsToTry = ["gemini-3.5-flash", "gemini-flash-latest", "gemini-3.1-flash-lite"];
      
      // Filter out any models that have hit daily quotas or session limits
      modelsToTry = modelsToTry.filter(m => !fallbackModelCache.has(m));
      if (modelsToTry.length === 0) {
        // Fallback safety if everything is exhausted
        modelsToTry = ["gemini-3.1-flash-lite", "gemini-3.5-flash", "gemini-flash-latest"];
      }

      let response = null;
      let lastError = null;

      const sleep = (ms: number) => new Promise((resolve) => setTimeout(resolve, ms));

      async function generateWithRetry(model: string, maxRetries = 2) {
        let delay = 300; // base delay in ms
        for (let attempt = 0; attempt <= maxRetries; attempt++) {
          try {
            console.log(`Attempting Gemini model ${model} (attempt ${attempt + 1}/${maxRetries + 1})...`);
            const res = await ai.models.generateContent({
              model: model,
              contents: contents,
              config: {
                systemInstruction: systemInstruction,
                temperature: 0.7,
              },
            });
            if (res && res.text) {
              return res;
            }
          } catch (err: any) {
            const errorMsg = String(err.message || "").toLowerCase();
            const isDailyLimit = 
              err.status === 429 ||
              errorMsg.includes("429") ||
              errorMsg.includes("quota exceeded") || 
              errorMsg.includes("resource exhausted") || 
              errorMsg.includes("limit: 20") || 
              errorMsg.includes("requests per day") ||
              errorMsg.includes("perday");

            if (isDailyLimit) {
              console.log(`Detected daily/rate quota limit for model ${model}. Storing in session cache to bypass future failures.`);
              fallbackModelCache.add(model);
              throw err; // Fail-fast immediately, no retries on this model!
            }

            console.log(`Attempt ${attempt + 1} for ${model} failed:`, err.message || err);
            
            // Retrying only on transient overload, or 503 errors
            const isTransient = 
              err.status === 503 || 
              errorMsg.includes("503") || 
              errorMsg.includes("unavailable") || 
              errorMsg.includes("high demand") || 
              errorMsg.includes("overloaded") || 
              errorMsg.includes("spikes in demand");

            if (!isTransient || attempt === maxRetries) {
              throw err;
            }
            
            const backoff = delay * Math.pow(1.5, attempt) + Math.random() * 100;
            console.log(`Transient failure. Retrying ${model} in ${Math.round(backoff)}ms...`);
            await sleep(backoff);
          }
        }
        throw new Error(`Model ${model} failed after retries`);
      }

      for (const model of modelsToTry) {
        try {
          response = await generateWithRetry(model, 2);
          if (response && response.text) {
            console.log(`Successfully generated medical consult text using: ${model}`);
            break;
          }
        } catch (err: any) {
          console.log(`Model ${model} failed to resolve:`, err.message || err);
          lastError = err;
        }
      }

      let responseText = "";
      if (response && response.text) {
        responseText = response.text;
      } else {
        console.log("All active consulting models failed or are overloaded. Serving offline medical fallback response.");
        responseText = `আসসালামু আলাইকুম। আমাদের এআই সহায়ক সাময়িকভাবে অতিরিক্ত ট্রাফিকের কারণে সাড়া দিতে পারছে না। তবে আপনার স্বাস্থ্য ও সেবা আমাদের কাছে অত্যন্ত গুরুত্বপূর্ণ।

**পরীক্ষা ও চিকিৎসা সেবা পেতে ড. খন্দকার মোহাম্মদ আরিফ হাসনাতের সাথে যোগাযোগ করুন:**
- 🏥 **চেম্বার ঠিকানা:** পপুলার কনসালটেশন সেন্টার (ইউনিট ৩), ধাপ, জেল রোড, রংপুর।
- 🗓️ **সময়সূচী:** প্রতি শনি থেকে বৃহস্পতিবার।
- 📞 **সিরিয়াল ও অ্যাপয়েন্টমেন্ট বুকিং হেল্পলাইন:** +880 1845-942318 (হেল্পলাইনটি থেকে বর্তমান সময়সূচী জানতে ও বুকিং সম্পন্ন করতে কল করুন)।
- 🚨 **জরুরী চিকিৎসা সেবা হেল্পলাইন (২৪/৭):** +880 1716068603 (যেকোনো জরুরী প্রয়োজনে অবিলম্বে যোগাযোগ করুন)।

**ক্যান্সার সচেতনতা ও প্রাথমিক পরামর্শ:**
1. **ব্রেস্ট ল্যাম্প (স্তনের চাকা):** কোনো প্রকার চাকা অনুভব করলে আতঙ্কিত না হয়ে নিয়মিত প্রতি মাসে 'ব্রেস্ট সেলফ এক্সামিনেশন' (Breast Self-Examination) করুন এবং অবিলম্বে ডাক্তারের পরামর্শ নিন।
2. **তামাক পরিহার করুন:** মুখগহ্বর ও গলায় ক্যান্সার প্রতিরোধ করতে জর্দা, গুল এবং সাদাপাতা পরিহার করুন।
3. **সতর্কতা চিহ্ন:** হঠাৎ অতিরিক্ত ওজন হ্রাস, দীর্ঘস্থায়ী গলার আওয়াজ পরিবর্তন বা কফ ইত্যাদি দেখা দিলে দ্রুত একজন অনকোলজিস্টের সাথে যোগাযোগ করুন।

⚠️ **বিশেষ সতর্কীকরণ (Disclaimer):**
এই তথ্যগুলো শুধুমাত্র সাধারণ সচেতনতা ও শিক্ষামূলক উদ্দেশ্যে। এটি কোনো শারীরিক বায়োপসি, পেশাদার স্টেজিং বা একজন বিশেষজ্ঞ অনকোলজিস্টের সরাসরি ক্লিনিকাল পরামর্শের বিকল্প নয়।`;
      }

      res.json({ text: responseText });
    } catch (error: any) {
      console.error("Gemini API backend error:", error);
      res.status(500).json({ error: error.message || "An error occurred during consulting." });
    }
  });

  // Vite integration
  if (process.env.NODE_ENV !== "production") {
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: "spa",
    });
    app.use(vite.middlewares);
    console.log("Vite middleware mounted in development mode.");
  } else {
    const distPath = path.join(process.cwd(), 'dist');
    app.use(express.static(distPath));
    app.get('*', (req, res) => {
      res.sendFile(path.join(distPath, 'index.html'));
    });
    console.log("Static files served from dist/ in production mode.");
  }

  app.listen(PORT, "0.0.0.0", () => {
    console.log(`Express application active on host 0.0.0.0:${PORT}`);
  });
}

startServer();
