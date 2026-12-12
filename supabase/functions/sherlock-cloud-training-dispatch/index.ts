import "jsr:@supabase/functions-js/edge-runtime.d.ts";
const corsHeaders={"Access-Control-Allow-Origin":"*","Access-Control-Allow-Headers":"authorization, apikey, content-type","Access-Control-Allow-Methods":"POST, OPTIONS","Cache-Control":"no-store"};
function reply(body:unknown,status=200){return new Response(JSON.stringify(body),{status,headers:{...corsHeaders,"Content-Type":"application/json"}});}
Deno.serve(async(req:Request)=>{
 if(req.method==="OPTIONS")return new Response("ok",{headers:corsHeaders});if(req.method!=="POST")return reply({error:"Method not allowed"},405);
 const token=Deno.env.get("GITHUB_ACTIONS_TOKEN");if(!token)return reply({error:"GitHub Actions trigger is not configured. Add GITHUB_ACTIONS_TOKEN to Supabase Edge Function secrets."},503);
 let input:Record<string,unknown>;try{input=await req.json();}catch{return reply({error:"Request body must be valid JSON."},400);}
 const sessions=String(input.sessions??"3"),minutes=String(input.training_minutes??"345"),maxSteps=String(input.max_steps??"0"),resumeSession=String(input.resume_session??"3"),resumeRunId=String(input.resume_run_id??"");
 if(!["1","2","3"].includes(sessions))return reply({error:"sessions must be 1, 2 or 3."},400);
 if(!/^\\d+$/.test(minutes)||Number(minutes)<1||Number(minutes)>345)return reply({error:"training_minutes must be an integer from 1 to 345."},400);
 if(!/^\\d+$/.test(maxSteps)||!Number.isSafeInteger(Number(maxSteps)))return reply({error:"max_steps must be a non-negative safe integer."},400);
 if(!["1","2","3"].includes(resumeSession))return reply({error:"resume_session must be 1, 2 or 3."},400);
 if(resumeRunId&&!/^\\d{1,20}$/.test(resumeRunId))return reply({error:"resume_run_id must contain digits only."},400);
 if(typeof input.detailed_profile!=="boolean")return reply({error:"detailed_profile must be true or false."},400);
 const payload={ref:"main",inputs:{sessions,training_minutes:minutes,max_steps:maxSteps,resume_session:resumeSession,resume_run_id:resumeRunId,detailed_profile:input.detailed_profile}};
 try{const r=await fetch("https://api.github.com/repos/sherlockdapoo/Sherlock-AI/actions/workflows/sherlock-cpu-cloud-training.yml/dispatches",{method:"POST",headers:{Accept:"application/vnd.github+json",Authorization:"Bearer "+token,"X-GitHub-Api-Version":"2022-11-28","Content-Type":"application/json"},body:JSON.stringify(payload)});if(r.status!==204){const detail=(await r.text()).slice(0,500);console.error("GitHub dispatch rejected",r.status,detail);return reply({error:r.status===401||r.status===403?"GitHub rejected the token. Check repository access and Actions: Read and write permission.":"GitHub could not dispatch the training workflow.",github_status:r.status},502);}return reply({ok:true,message:"Workflow dispatch accepted. GitHub Actions will create the run shortly."},202);}catch(e){console.error("GitHub dispatch request failed",e);return reply({error:"Could not reach GitHub Actions."},502);}
});
