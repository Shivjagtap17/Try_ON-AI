"use client";

import { Suspense, useEffect, useMemo, useRef } from "react";
import { Canvas, useThree } from "@react-three/fiber";
import { ContactShadows, Environment, Grid, OrbitControls, useGLTF } from "@react-three/drei";
import type { OrbitControls as OrbitControlsImpl } from "three-stdlib";
import * as THREE from "three";

export type CameraPreset = "front" | "side" | "back" | "reset";
export type LightingPreset = "studio" | "warm" | "cool" | "dramatic";

interface GLBNodeProps {
  url: string;
}

function GLBNode({ url }: GLBNodeProps) {
  const { scene } = useGLTF(url);
  const cloned = useMemo(() => scene.clone(true), [scene]);
  return <primitive object={cloned} />;
}

function CameraController({
  preset,
  triggerId,
}: {
  preset: CameraPreset;
  triggerId: number;
}) {
  const { camera } = useThree();
  const controlsRef = useRef<OrbitControlsImpl | null>(null);

  useEffect(() => {
    const positions: Record<CameraPreset, [number, number, number]> = {
      front: [0, 1.05, 2.5],
      side: [2.5, 1.05, 0],
      back: [0, 1.05, -2.5],
      reset: [1.1, 1.15, 2.3],
    };
    const [x, y, z] = positions[preset];
    camera.position.set(x, y, z);
    if (controlsRef.current) {
      controlsRef.current.target.set(0, 0.9, 0);
      controlsRef.current.update();
    }
  }, [preset, triggerId, camera]);

  return (
    <OrbitControls
      ref={controlsRef}
      enableDamping
      dampingFactor={0.08}
      minDistance={1.1}
      maxDistance={5.5}
      target={[0, 0.9, 0]}
    />
  );
}

function StudioLighting({ preset }: { preset: LightingPreset }) {
  if (preset === "warm") {
    return (
      <>
        <ambientLight intensity={0.45} color="#fff1dc" />
        <directionalLight position={[2.5, 3.5, 2.5]} intensity={1.6} color="#ffd7a8" castShadow />
        <directionalLight position={[-2.5, 2.0, -2.0]} intensity={0.7} color="#ffe7c7" />
        <Environment preset="sunset" />
      </>
    );
  }
  if (preset === "cool") {
    return (
      <>
        <ambientLight intensity={0.5} color="#e2eeff" />
        <directionalLight position={[2.0, 4.0, 2.5]} intensity={1.4} color="#dbeafe" castShadow />
        <directionalLight position={[-2.5, 2.0, -2.0]} intensity={0.9} color="#93c5fd" />
        <Environment preset="city" />
      </>
    );
  }
  if (preset === "dramatic") {
    return (
      <>
        <ambientLight intensity={0.22} />
        <spotLight position={[2.2, 3.5, 1.8]} angle={0.45} penumbra={0.6} intensity={2.6} color="#fde68a" castShadow />
        <directionalLight position={[-2.5, 2.5, -2.5]} intensity={1.1} color="#60a5fa" />
        <Environment preset="night" />
      </>
    );
  }
  return (
    <>
      <ambientLight intensity={0.55} />
      <directionalLight position={[2.5, 3.5, 3.0]} intensity={1.5} castShadow />
      <directionalLight position={[-2.5, 2.0, -2.5]} intensity={0.8} />
      <Environment preset="studio" />
    </>
  );
}

export interface AvatarCanvasProps {
  bodyGlbUrl: string | null;
  garmentGlbUrls?: string[];
  cameraPreset: CameraPreset;
  cameraTriggerId: number;
  lightingPreset: LightingPreset;
}

export function AvatarCanvas({
  bodyGlbUrl,
  garmentGlbUrls = [],
  cameraPreset,
  cameraTriggerId,
  lightingPreset,
}: AvatarCanvasProps) {
  return (
    <div className="relative h-[540px] w-full overflow-hidden rounded-2xl border border-white/10 bg-gradient-to-b from-[#141926] to-[#080a0f]">
      {!bodyGlbUrl && garmentGlbUrls.length === 0 ? (
        <div className="flex h-full flex-col items-center justify-center p-6 text-center">
          <p className="text-base font-medium text-gray-200">No 3D Avatar Loaded</p>
          <p className="mt-1 max-w-sm text-xs text-gray-400">
            Generate your personalized 3D avatar from front, side, and back photos or load a saved avatar or MGN 3D subject.
          </p>
        </div>
      ) : (
        <Canvas
          shadows
          dpr={[1, 2]}
          camera={{ position: [1.1, 1.15, 2.3], fov: 42, near: 0.05, far: 50 }}
          gl={{ toneMapping: THREE.ACESFilmicToneMapping, toneMappingExposure: 1.05 }}
        >
          <StudioLighting preset={lightingPreset} />
          <Suspense fallback={null}>
            {/* Avatar entity and Garment entities remain strictly separate scene-graph nodes */}
            <group name="avatar_entity">
              {bodyGlbUrl && <GLBNode key={bodyGlbUrl} url={bodyGlbUrl} />}
            </group>
            <group name="garment_entities">
              {garmentGlbUrls.map((gUrl) => (
                <GLBNode key={gUrl} url={gUrl} />
              ))}
            </group>
          </Suspense>
          <ContactShadows position={[0, 0.002, 0]} opacity={0.45} scale={4} blur={2.2} far={2.5} />
          <Grid
            position={[0, 0, 0]}
            args={[6, 6]}
            cellSize={0.25}
            cellThickness={0.5}
            cellColor="#1f2937"
            sectionSize={1}
            sectionThickness={1}
            sectionColor="#374151"
            fadeDistance={6}
          />
          <CameraController preset={cameraPreset} triggerId={cameraTriggerId} />
        </Canvas>
      )}
    </div>
  );
}
