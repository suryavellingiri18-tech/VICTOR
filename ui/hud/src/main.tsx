import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import "./index.css";
import App from "./App";
import { ActivityStrip } from "./components/ActivityStrip";

const viewParam =
  typeof window !== "undefined"
    ? new URLSearchParams(window.location.search).get("view")
    : null;

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    {viewParam === "activity-strip" ? <ActivityStrip /> : <App />}
  </StrictMode>
);
