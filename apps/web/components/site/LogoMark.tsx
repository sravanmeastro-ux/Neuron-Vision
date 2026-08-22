import Image from "next/image";
import { cn } from "@/lib/utils";

export function LogoMark({
  size = 32,
  className,
  priority = false,
}: {
  size?: number;
  className?: string;
  priority?: boolean;
}) {
  return (
    <Image
      src="/logo.png"
      alt=""
      width={size}
      height={size}
      className={cn("object-contain", className)}
      priority={priority}
    />
  );
}
