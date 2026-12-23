import axios from "axios";
const client=axios.create({baseURL:import.meta.env.VITE_API_BASE_URL||"",timeout:20000});
export const api={
  health:(signal)=>client.get("/health",{signal}).then(r=>r.data),
  crops:(signal)=>client.get("/api/crops",{signal}).then(r=>r.data),
  locations:(params={},signal)=>client.get("/api/locations",{params,signal}).then(r=>r.data),
  predict:(data)=>client.post("/api/predict-yield",data).then(r=>r.data),
  recommend:(data)=>client.post("/api/recommend-crop",data).then(r=>r.data),
  analytics:(params={},signal)=>client.get("/api/analytics",{params,signal}).then(r=>r.data),
  performance:(signal)=>client.get("/api/model-performance",{signal}).then(r=>r.data),
};
export function errorText(error){
  const d=error?.response?.data?.detail;
  if(Array.isArray(d))return d.map(x=>x.loc?.slice(1).join(".")+": "+x.msg).join("; ");
  if(typeof d==="string")return d;
  return error?.code==="ECONNABORTED"?"The API took too long. Please retry.":"Could not reach SmartAgri API. Make sure FastAPI is running on port 8000.";
}
