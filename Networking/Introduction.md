# Introduction to Networking

A network is a collection of nodes connected together for data exchange e.g. voice, video, storage or management. A network desirably has a high bandwidth, low latency, high availability, scalability, and secured. Network component: end node (compute, storage, management - used as source / destination node of the traffic carried by network), intermediate nodes (switches, routers receive the traffic by the end node and make traffic forwarding decision)

## Forming a network:

Every end node has NIC (hardware component that resides in a slot and has >=1 network port). A cable is plugged into the NIC port to connect it to a switch port.For end nodes to communicate with each other, they must implement the same communication protocols concurrently as defined by protocol suite (each has varying protocols combination) according to different communication types. Each protocol defines a common communication rules (e.g. setup and termination of data transfer session, message format and error and system messages) between devices and has its own responsibility for a specific set of activities.

## Data transmission flow to an application

To understand how data is transmitted to an application: <br>
Application messages created by the application layer passes down through lower layers of the TCP/IP model, where each layer encapsulates via prepending its own relevant information as a control header/layer header to data from the layers above (at the Link layer, appending a trailer for error checking). At the end of encapsulation, the resulting frame is transmitted as bits across the physical medium (e.g. optical fiber, copper wire) to the receiving host that utilizes the prepended layer headers and trailer to de-encapsulate and extract the original application data.

## Models in Networking:

1. Open Systems Interconnection (OSI Model) is a generic ISO/IEC 7498-1 reference model and protocol-independent standard that breaks down different functionalities of network communication that are commonly used by computer systems to communicate over the network into 7 distinct layers. A layered network model standardizes interfaces, facilitates modular engineering and accelerates evolution while ensuring interoperability.TCP/IP model is developed as an implementation of OSI model, supporting end to end data communication.
2. TCP/IP is a protocol suite named after **Transmission Control Protocol (TCP)** and **Internet Protocol (IP)**. It was the system protocol for ARPAnet network created by the U.S. Department of Defense for data transport between computers at different locations by creating alternate routes. The network was then abolished but TCP/IP continued evolving according to the changing requirements of the Internet. TCP/IP now is a 4-layered protocol (bottom-up: Network Access/Link -> Internet -> Transport -> Application) with each specifying how data is packetized, addressed, transmitted, routed and received to provide a complete data communication flow. E.g.:

### Application layer protocols

* **Protocol**: HTTP, DNS, SMTP, FTP, SSH, DHCP, TLS etc (OSI layer 5-7)
* **PDU**: Message or data and its format used by programs to communicate
* **Scope**: Data representation, Encryption, Compression, Session Management
* **Failure modes**: name resolution errors, TLS cert failure, auth errors, malformed messages, unsupported protocol versions, HTTP error response.

### Transport layer protocols

* **Protocol**: TCP & UDP (OSI layer 4)
* **PDU**: TCP segment or UDP datagram (containing e.g. port numbers - source and destination for TCP; destination for UDP)
* **Scope**: TCP divides data into numbered segments for ordered sequential data transmission to the target destination and numbered to create a sequence for data transmission to the target destination; UDP sends discrete un-sequenced datagrams to target destination. Use IP + port number + protocol for multiplexing outgoing data from multiple applications on the same host and de-multiplexing multiple incoming segments/datagrams to the correct source socket/application endpoint (TCP demultiplexes to src IP, src port, dest IP, dest port; UDP by dest IP, dest port).
* **Failure modes**: failed to guarantee application operation completion, connection dropped after sending request but before receiving response; Connection timeout, refused ports, reset connections, repeated retransmission, attempts to send datagrams to unavailable service.

### Internet layer protocols

* **Protocol**: IPv4/IPv6 with ICMP (OSI layer 3)
* **PDU**: IP packet/datagrams (containing source and destination IP, IP Protocol for IPv4 and Next Header for IPv6)
* **Preliminary**: Before prepending IP header (containing IP Protocol or Next Header) to the segment / datagram, the client application calls the OS resolver which sends 2 DNS lookup queries (DNS is a layered set of caches and servers spread over browser, OS caches, local network router, recursive resolver by ISP or public cloud etc) to retrieve both IPv4 and IPv6 records. Using the Happy Eyeballs (Fast Fallback) algorithm, the application opens a socket each tied to each IP version and races the connection attempts that favors IPv6 and fallback to IPv4 if IPv6 connection stalls. The OS binds an ephemeral port to the won/outgoing socket while closes the losing socket and registers a 5-tuple (Protocol, Src IP, Src Port, Dest IP, Dest Port) in the OS internal memory for lookups when routing traffic back to the exact request application. The OS kernel (Internet layer) looks up the routing table and select an outgoing interface and next IP hop through the longest prefix match. It covers the following different scenarios:
    * **Same host (loopback / own IP)**: IP packets are delivered internally via virtual loopback interface, skipping ARP/NDP, FCS and physical hardware that happen in the link layers and hands over the payload up to the transport layer for port/socket matching.
    * **Different host, same local subnet (IP ranges)**: The next-hop IP is set to have the target destination IP.
    * **Remote network**: The next-hop IP is a router / default gateway.
After identifying the next hop-IP and before transmitting to the Link layer, the IPv4 specifically calculates the header checksum (absent in IPv6) over the header fields and prepends them to IPv4 header alongside TTL (Hop limit in IPv6) that prevents infinite network looping. Header checksum acts as an error detection mechanism to catch data corruption i.e. bits flipped in the IPv4 header during transit.
* **Scope**: Route data packets across interconnected networks and send them to the target destination node.
* **Failure modes**: Incorrect addresses, missing routes, packet loss, expired hop limits, IP-based filtering

### Network access / Data Link layer protocols

* **Protocol**: Ethernet, Wifi, Cellular links, Address Resolution Protocol (ARP) (OSI layer 1-2)
* **PDU**: Frames (crucial elements: source and destination MAC address)
* **Preliminary**: For the initial link device that receives the IP packet, ARP/NDP resolves the next-hop IP to a MAC address. The Link-layer driver/NIC prepends the link layer header and appends Frame Check Sequence (FCS) via Cyclic Redundancy Check (CRC) algorithm calculate over Link-layer header and payload as a trailer. The frame is sent off as radio waves, electrical signals or light pulses to the next destination. When the next hop receives the frame, its Link-layer/NIC recalculates FCS over the received frame header and payload and checks whether the recalculated FCS matches with the transmitted one. If it matches, no transit corruption occur, a Layer 2 switch reads the destination MAC and forwards the untouched frame by the destination MAC address whereas a Layer 3 device (router or destination host) de-encapsulate the Link-layer header to reveal the IP header for IPv4 header checksum verification (1's-complement sum over the header fields; skipped for IPv6). Failing either to match the FCS or passing the IPv4 header checksum verification drops the packet at Layer 2 and 3 respectively, and respectively increases the CRC error and IP header error counter on the device. Higher layers like TCP notice missing data and retransmit it (UDP requires explicit handling for recovery). If the IPv4 header checksum verification passes, the IP address is looked up in the device's routing table. If the destination IP belongs to the router / destination host, it delivers the IP packet locally for further de-encapsulation by higher layers. Otherwise, if the destination matches a route in another network, it first checks whether the current IP header's TTL/Hop Limit is 1 or 0 (it becomes 0 after decremented by 1 for arriving the current router), the packet is dropped and typically returns ICMP Time Exceeded error (IPv4) or ICMPv6 Time Exceeded error (IPv6) else its TTL decreases by 1, updates the IPv4 header checksum (for IPv4) before re-encapsulating the IP packet with the new outgoing Link-layer header, containing the outgoing interface's MAC address as source and next-hop destination MAC address of the next device plus a newly calculated FCS. If no suitable route is found, the packet is dropped with error ICMP Destination Network Unreachable in IPv4 or ICMPv6 Destination Unreachable in IPv6.
* **Scope:** Frames are forwarded in the local network (by switches in layer 2 terms) and converted into a stream of bits once they reach the physical layer (layer 1) before being placed onto the network medium for transmission.
* **Failure modes:** Missing local address resolution, weak wireless signal, incorrect VLAN membership, frame error, failed interfaces and disconnected media.