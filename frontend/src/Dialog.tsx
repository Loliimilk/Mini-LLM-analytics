import { useLayoutEffect, useRef, type ReactNode } from "react";
import { X } from "lucide-react";
import s from "./workspace.module.css";

interface Props {
  title: string;
  close: () => void;
  children: ReactNode;
  anchor?: HTMLElement;
  drawer?: boolean;
  locked?: boolean;
}

export function Dialog({
  title,
  close,
  children,
  anchor,
  drawer,
  locked,
}: Props) {
  const ref = useRef<HTMLDialogElement>(null);

  useLayoutEffect(() => {
    const dialog = ref.current!;
    function place() {
      if (!anchor) return;
      const rect = anchor.getBoundingClientRect();
      const left =
        Math.min(document.documentElement.clientWidth - 10, rect.right) -
        dialog.offsetWidth;
      const top = Math.min(
        rect.bottom + 7,
        window.innerHeight - dialog.offsetHeight - 10,
      );
      dialog.style.left = Math.max(left, 10) + "px";
      dialog.style.top = Math.max(top, 10) + "px";
    }
    dialog.showModal();
    place();
    const observer = new ResizeObserver(place);
    observer.observe(dialog);
    window.addEventListener("resize", place);
    return () => {
      window.removeEventListener("resize", place);
      observer.disconnect();
      dialog.close();
    };
  }, [anchor]);

  return (
    <dialog
      className={drawer ? s.drawer : anchor ? s.popover : s.modal}
      ref={ref}
      aria-label={title}
      onCancel={(event) => {
        event.preventDefault();
        if (!locked) close();
      }}
      onClick={(event) => {
        if (locked || event.target !== event.currentTarget) return;
        const r = event.currentTarget.getBoundingClientRect();
        if (
          event.clientX < r.left ||
          event.clientX > r.right ||
          event.clientY < r.top ||
          event.clientY > r.bottom
        )
          close();
      }}
    >
      <div className={s.split}>
        <h2>{title}</h2>
        <button aria-label="Close" disabled={locked} onClick={close}>
          <X size={18} />
        </button>
      </div>
      {children}
    </dialog>
  );
}
