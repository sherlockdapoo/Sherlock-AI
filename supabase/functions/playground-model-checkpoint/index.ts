import "jsr:@supabase/functions-js/edge-runtime.d.ts";

const corsHeaders = {
  "Access-Control-Allow-Origin": "*",
  "Access-Control-Allow-Headers": "authorization, apikey, content-type",
  "Access-Control-Allow-Methods": "GET, OPTIONS",
  "Cache-Control": "no-store",
};

function json(body: unknown, status = 200) {
  return new Response(JSON.stringify(body), {
    status,
    headers: { ...corsHeaders, "Content-Type": "application/json" },
  });
}

Deno.serve(async (req: Request) => {
  if (req.method === "OPTIONS") return new Response("ok", { headers: corsHeaders });
  if (req.method !== "GET") return json({ error: "Method not allowed" }, 405);

  const supabaseUrl = Deno.env.get("SUPABASE_URL");
  let serviceKey = Deno.env.get("SUPABASE_SERVICE_ROLE_KEY") || "";
  if (!serviceKey) {
    try {
      const keys = JSON.parse(Deno.env.get("SUPABASE_SECRET_KEYS") || "{}");
      serviceKey = keys.default || "";
    } catch {
      serviceKey = "";
    }
  }
  if (!supabaseUrl || !serviceKey) {
    console.error("Cloud checkpoint signer is missing its server-side Supabase credentials.");
    return json({ error: "Cloud checkpoint service is not configured." }, 503);
  }

  const bucket = "sherlock-model-checkpoints";
  const objectPath = "v2/latest/checkpoint.json";
  const expiresIn = 300;
  const signEndpoint = supabaseUrl.replace(/\/$/, "") +
    "/storage/v1/object/sign/" + bucket + "/" + objectPath;

  try {
    const signed = await fetch(signEndpoint, {
      method: "POST",
      headers: {
        apikey: serviceKey,
        Authorization: "Bearer " + serviceKey,
        "Content-Type": "application/json",
      },
      body: JSON.stringify({ expiresIn }),
    });
    if (!signed.ok) {
      const detail = (await signed.text()).slice(0, 300);
      console.error("Storage signing failed:", signed.status, detail);
      return json({ error: "The latest cloud checkpoint is not available yet." }, 404);
    }
    const payload = await signed.json();
    const rawPath = String(payload.signedURL || payload.signedUrl || "");
    if (!rawPath) return json({ error: "Storage did not return a signed URL." }, 502);
    const signedUrl = /^https?:\/\//i.test(rawPath)
      ? rawPath
      : supabaseUrl.replace(/\/$/, "") + "/storage/v1/" + rawPath.replace(/^\/+/, "");
    return json({ signedUrl, expiresIn });
  } catch (error) {
    console.error("Cloud checkpoint signing request failed:", error);
    return json({ error: "Could not connect to cloud model storage." }, 502);
  }
});
