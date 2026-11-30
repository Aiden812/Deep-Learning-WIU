Pod::Spec.new do |s|
  s.name           = 'MouthLidar'
  s.version        = '1.0.0'
  s.summary        = 'ARKit mouth recorder with optional LiDAR depth for SmileCheck SG.'
  s.description    = <<-DESC
  Records colour frames, ARKit camera poses and (on supported LiDAR-equipped devices,
  via ARKit's smoothed scene depth) 16-bit millimetre depth maps, plus a manifest.jsonl
  the repo's recon3d server consumes directly as its "LiDAR path".
  DESC
  s.author         = 'SmileCheck SG'
  s.homepage       = 'https://example.invalid/smilecheck'
  s.license        = { :type => 'BSD-3-Clause' }
  s.platforms      = { :ios => '16.4' }
  s.source         = { git: '' }
  s.static_framework = true

  s.dependency 'ExpoModulesCore'

  # Swift/Objective-C compatibility
  s.pod_target_xcconfig = {
    'DEFINES_MODULE' => 'YES',
    'SWIFT_COMPILATION_MODE' => 'wholemodule'
  }

  s.source_files = '**/*.{h,m,swift}'
  s.private_header_files = '**/*.h'
end
