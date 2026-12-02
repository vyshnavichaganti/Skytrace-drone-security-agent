import { BrowserRouter, Navigate, Route, Routes } from "react-router-dom";
import { Layout } from "./components/Layout";
import { AnalystPage } from "./pages/AnalystPage";
import { DashboardPage } from "./pages/DashboardPage";
import { InvestigationPage } from "./pages/InvestigationPage";
import { PatrolExplorerPage } from "./pages/PatrolExplorerPage";

export function App() {
  return (
    <BrowserRouter>
      <Layout>
        <Routes>
          <Route path="/" element={<DashboardPage />} />
          <Route path="/patrols" element={<PatrolExplorerPage />} />
          <Route path="/patrols/:runId" element={<PatrolExplorerPage />} />
          <Route path="/investigate" element={<InvestigationPage />} />
          <Route path="/events/:eventId" element={<InvestigationPage />} />
          <Route path="/analyst" element={<AnalystPage />} />
          <Route path="*" element={<Navigate to="/" replace />} />
        </Routes>
      </Layout>
    </BrowserRouter>
  );
}

export default App;
