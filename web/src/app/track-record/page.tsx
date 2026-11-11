import type { Metadata } from "next";
import { TrackView } from "@/components/TrackView";
import { Badge, Empty, Icon, Panel, PageHead } from "@/components/ui";
import { loadMarket, loadTrack } from "@/lib/data";
import { date } from "@/lib/format";

export const metadata: Metadata = { title: "Live Track Record" };

export default function TrackRecordPage() {
  const t = loadTrack();
  const symbols = Object.fromEntries((loadMarket()?.stocks ?? []).map((s) => [s.ticker, s.symbol]));
  return (
    <>
      <PageHead
        title="Live Track Record"
        sub="Every published target is logged before the market opens and scored automatically after close."
        aside={
          t?.start ? (
            <Badge tone="acc"><Icon name="clock" size={12} />Live since {date(t.start)}</Badge>
          ) : (
            <Badge>Not started yet</Badge>
          )
        }
      />
      {t ? (
        <TrackView t={t} symbols={symbols} />
      ) : (
        <Panel>
          <Empty title="Forward-test data is not available">
            The export has not run yet. The first rows are logged by the daily job after the close.
          </Empty>
        </Panel>
      )}
    </>
  );
}
