import { Dashboard } from "@/components/Dashboard";
import { Empty, Panel, PageHead } from "@/components/ui";
import { loadMarket, loadTrack } from "@/lib/data";
import { date } from "@/lib/format";

export default function DashboardPage() {
  const m = loadMarket();
  const t = loadTrack();
  return (
    <>
      <PageHead
        title="Market Dashboard"
        sub="AI-assisted research and next-day market outlook"
        aside={m && <span className="small t2">Data as of close, {date(m.as_of)}</span>}
      />
      {m ? (
        <Dashboard m={m} track={t} />
      ) : (
        <Panel>
          <Empty title="Market data is not available">
            The daily export has not run yet. Run <code>python scripts/export_web.py</code> after the daily job.
          </Empty>
        </Panel>
      )}
    </>
  );
}
