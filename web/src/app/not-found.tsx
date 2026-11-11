import Link from "next/link";
import { Empty, Panel } from "@/components/ui";

export default function NotFound() {
  return (
    <Panel>
      <Empty title="Page not found" action={<Link className="btn" href="/">Go to the dashboard</Link>}>
        The page doesn&apos;t exist. To find a stock, use the search at the top or press /.
      </Empty>
    </Panel>
  );
}
