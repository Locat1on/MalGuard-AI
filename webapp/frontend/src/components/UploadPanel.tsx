import { useRef, useState } from "react";
import { IconUpload, IconLoader2 } from "@tabler/icons-react";

interface UploadPanelProps {
  onAnalyze: (file: File) => void;
  isAnalyzing: boolean;
}

const ALLOWED_EXTENSIONS = [".exe", ".dll"];
const MAX_FILE_SIZE = 20 * 1024 * 1024;

export function UploadPanel({ onAnalyze, isAnalyzing }: UploadPanelProps) {
  const [isDragging, setIsDragging] = useState(false);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);
  const inputRef = useRef<HTMLInputElement>(null);

  function handleFiles(files: FileList | null) {
    if (isAnalyzing) return;

    const file = files?.[0];
    if (!file) return;

    const extension = file.name.slice(file.name.lastIndexOf(".")).toLowerCase();
    if (!ALLOWED_EXTENSIONS.includes(extension)) {
      setErrorMessage("仅支持 Windows PE 可执行文件（.exe / .dll）");
      if (inputRef.current) inputRef.current.value = "";
      return;
    }

    if (file.size > MAX_FILE_SIZE) {
      setErrorMessage("文件过大，建议不要超过 20MB");
      if (inputRef.current) inputRef.current.value = "";
      return;
    }

    setErrorMessage(null);
    onAnalyze(file);
    if (inputRef.current) inputRef.current.value = "";
  }

  return (
    <div className="rounded-lg border border-hairline-soft bg-canvas p-8">
      <h2 className="font-sans text-lg font-medium text-ink">上传待检测文件</h2>
      <p className="mt-1 text-sm text-steel">
        支持 Windows PE 可执行文件（.exe / .dll）。文件仅用于本次分析，不会被保留。
      </p>

      <button
        type="button"
        onClick={() => inputRef.current?.click()}
        onDragOver={(e) => {
          e.preventDefault();
          setIsDragging(true);
        }}
        onDragLeave={() => setIsDragging(false)}
        onDrop={(e) => {
          e.preventDefault();
          setIsDragging(false);
          handleFiles(e.dataTransfer.files);
        }}
        disabled={isAnalyzing}
        className={`mt-6 flex w-full flex-col items-center justify-center gap-3 rounded-md border-2 border-dashed px-6 py-14 text-center transition-colors ${
          isDragging
            ? "border-primary bg-cream-light"
            : "border-hairline-strong bg-surface"
        }`}
      >
        {isAnalyzing ? (
          <>
            <IconLoader2 className="animate-spin text-primary" size={32} stroke={1.5} />
            <span className="text-sm font-medium text-steel">正在分析样本，请稍候...</span>
          </>
        ) : (
          <>
            <IconUpload className="text-steel" size={32} stroke={1.5} />
            <span className="text-sm font-medium text-ink">
              拖拽文件到此处，或点击选择
            </span>
          </>
        )}
      </button>

      {errorMessage && (
        <p className="mt-3 text-sm font-medium text-red-600">{errorMessage}</p>
      )}

      <input
        ref={inputRef}
        type="file"
        accept=".exe,.dll"
        className="hidden"
        onChange={(e) => handleFiles(e.target.files)}
      />
    </div>
  );
}
