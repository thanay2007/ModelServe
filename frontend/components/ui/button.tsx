import * as React from "react";
import { Slot } from "@radix-ui/react-slot";
import { cva, type VariantProps } from "class-variance-authority";
import { twMerge } from "tailwind-merge";
const variants = cva(
  "btn inline-flex items-center justify-center gap-2 transition-colors disabled:opacity-50 disabled:pointer-events-none",
  {
    variants: {
      variant: {
        default: "primary",
        outline: "secondary",
        ghost: "ghost",
        danger: "danger",
      },
      size: { default: "", sm: "small", lg: "large", icon: "square" },
    },
    defaultVariants: { variant: "default", size: "default" },
  },
);
export function Button({
  asChild,
  variant,
  size,
  className,
  ...props
}: React.ComponentProps<"button"> &
  VariantProps<typeof variants> & { asChild?: boolean }) {
  const Comp = asChild ? Slot : "button";
  return (
    <Comp
      className={twMerge(variants({ variant, size }), className)}
      {...props}
    />
  );
}
